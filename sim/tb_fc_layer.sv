`timescale 1ns/1ps

module tb_fc_layer;

    reg clk = 0;
    always #5 clk = ~clk;

    reg resetn = 0;
    reg start = 0;

    reg input_we = 0;
    reg [15:0] input_addr = 0;
    reg signed [15:0] input_data = 0;

    wire busy, done, score_valid;
    wire [3:0] score_addr;
    wire signed [39:0] score_data;
    wire [3:0] prediction;

    reg signed [15:0] source [0:47];
    reg signed [39:0] golden [0:9];

    integer digit;
    integer total_checked = 0;

    fc_layer dut (
        .clk(clk),
        .resetn(resetn),
        .start(start),
        .input_we(input_we),
        .input_addr(input_addr),
        .input_data(input_data),
        .busy(busy),
        .done(done),
        .score_valid(score_valid),
        .score_addr(score_addr),
        .score_data(score_data),
        .prediction(prediction)
    );

    task run_image;
        input integer digit_number;

        integer i, checked, cycles, handle;
        integer expected_prediction;
        string input_file, golden_file;

        begin
            input_file = $sformatf(
                "vectors/digit_%0d/pool2.mem", digit_number
            );

            golden_file = $sformatf(
                "vectors/digit_%0d/scores.mem", digit_number
            );

            handle = $fopen(input_file, "r");
            if (handle == 0)
                $fatal(1, "Missing %s", input_file);
            $fclose(handle);

            handle = $fopen(golden_file, "r");
            if (handle == 0)
                $fatal(1, "Missing %s", golden_file);
            $fclose(handle);

            $readmemh(input_file, source);
            $readmemh(golden_file, golden);

            // Determine the expected prediction from Python's scores,
            // rather than assuming the true label was classified correctly.
            expected_prediction = 0;

            for (i = 1; i < 10; i = i + 1)
                if (golden[i] > golden[expected_prediction])
                    expected_prediction = i;

            for (i = 0; i < 48; i = i + 1) begin
                @(negedge clk);
                input_we = 1;
                input_addr = i;
                input_data = source[i];
            end

            @(negedge clk);
            input_we = 0;
            start = 1;

            @(negedge clk);
            start = 0;

            checked = 0;
            cycles = 0;

            while (!done && cycles < 20000) begin
                @(posedge clk);
                #1;
                cycles = cycles + 1;

                if (score_valid) begin
                    if (checked >= 10)
                        $fatal(1, "Too many scores");

                    if (score_addr !== checked[3:0])
                        $fatal(1, "Score address mismatch");

                    if (score_data !== golden[checked])
                        $fatal(
                            1,
                            "Digit %0d class %0d: expected %0d got %0d",
                            digit_number,
                            checked,
                            golden[checked],
                            score_data
                        );

                    checked = checked + 1;
                end
            end

            if (!done)
                $fatal(1, "FC timeout");

            if (checked != 10)
                $fatal(1, "Incorrect score count");

            if (busy !== 1'b0)
                $fatal(1, "busy remained asserted");

            if (prediction !== expected_prediction[3:0])
                $fatal(
                    1,
                    "Prediction mismatch: expected %0d got %0d",
                    expected_prediction,
                    prediction
                );

            total_checked = total_checked + checked;

            $display(
                "PASS digit %0d: all 10 scores matched; prediction=%0d",
                digit_number,
                prediction
            );
        end
    endtask

    initial begin
        repeat (3) @(negedge clk);
        resetn = 1;

        // Consecutive images without resetting.
        for (digit = 0; digit < 10; digit = digit + 1)
            run_image(digit);

        $display(
            "ALL FC TESTS PASSED: %0d scores and 10 predictions checked",
            total_checked
        );
        $stop;
    end

endmodule