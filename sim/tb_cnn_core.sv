`timescale 1ns/1ps

module tb_cnn_core;

    reg clk = 0;
    always #5 clk = ~clk;

    reg resetn = 0;
    reg start = 0;

    reg pixel_we = 0;
    reg [15:0] pixel_addr = 0;
    reg [7:0] pixel_data = 0;

    wire busy, done;
    wire [31:0] cycles;
    wire [3:0] prediction;
    wire score_valid;
    wire [3:0] score_addr;
    wire signed [39:0] score_data;

    reg [7:0] pixels [0:783];
    reg signed [39:0] golden [0:9];

    integer digit;
    integer total_scores = 0;

    cnn_core dut (
        .clk(clk),
        .resetn(resetn),
        .start(start),
        .pixel_we(pixel_we),
        .pixel_addr(pixel_addr),
        .pixel_data(pixel_data),
        .busy(busy),
        .done(done),
        .cycles(cycles),
        .prediction(prediction),
        .score_valid(score_valid),
        .score_addr(score_addr),
        .score_data(score_data)
    );

    task run_image;
        input integer digit_number;

        integer i, checked, elapsed, handle;
        integer expected_prediction;
        string pixel_file, score_file;

        begin
            pixel_file = $sformatf(
                "vectors/digit_%0d/pixels.mem",
                digit_number
            );

            score_file = $sformatf(
                "vectors/digit_%0d/scores.mem",
                digit_number
            );

            handle = $fopen(pixel_file, "r");
            if (handle == 0)
                $fatal(1, "Missing %s", pixel_file);
            $fclose(handle);

            handle = $fopen(score_file, "r");
            if (handle == 0)
                $fatal(1, "Missing %s", score_file);
            $fclose(handle);

            $readmemh(pixel_file, pixels);
            $readmemh(score_file, golden);

            expected_prediction = 0;

            for (i = 1; i < 10; i = i + 1)
                if (golden[i] > golden[expected_prediction])
                    expected_prediction = i;

            // Send only the original 8-bit pixels.
            for (i = 0; i < 784; i = i + 1) begin
                @(negedge clk);
                pixel_we = 1;
                pixel_addr = i;
                pixel_data = pixels[i];
            end

            @(negedge clk);
            pixel_we = 0;
            start = 1;

            @(negedge clk);
            start = 0;

            checked = 0;
            elapsed = 0;

            while (!done && elapsed < 300000) begin
                @(posedge clk);
                #1;
                elapsed = elapsed + 1;

                if (score_valid) begin
                    if (checked >= 10)
                        $fatal(1, "Too many scores");

                    if (score_addr !== checked[3:0])
                        $fatal(1, "Score address mismatch");

                    if (score_data !== golden[checked])
                        $fatal(
                            1,
                            "Image %0d class %0d: expected %0d got %0d",
                            digit_number,
                            checked,
                            golden[checked],
                            score_data
                        );

                    checked = checked + 1;
                end
            end

            if (!done)
                $fatal(1, "Complete CNN timed out");

            if (checked != 10)
                $fatal(1, "Expected 10 scores, got %0d", checked);

            if (busy !== 1'b0)
                $fatal(1, "busy remained asserted");

            if (prediction !== expected_prediction[3:0])
                $fatal(
                    1,
                    "Expected prediction %0d, got %0d",
                    expected_prediction,
                    prediction
                );

            total_scores = total_scores + checked;

            $display(
                "PASS image label %0d: prediction=%0d, all scores match, cycles=%0d",
                digit_number,
                prediction,
                cycles
            );
        end
    endtask

    initial begin
        repeat (3) @(negedge clk);
        resetn = 1;

        // Run all images without resetting between them.
        for (digit = 0; digit < 10; digit = digit + 1)
            run_image(digit);

        $display(
            "FULL CNN PASSED: 10 images, %0d matching scores",
            total_scores
        );
        $stop;
    end

endmodule