`timescale 1ns/1ps

module tb_cnn_demo #(
    parameter IMAGE_DIGIT = 7
);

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

    // Signals intended for clear report waveforms.
    wire [3:0] input_digit = IMAGE_DIGIT;

    integer expected_digit;
    integer predicted_digit = -1;  // -1 means no result yet.
    integer pixels_uploaded = 0;

    reg result_valid = 0;
    reg test_pass = 0;
    reg [31:0] inference_cycles = 0;

    typedef enum logic [3:0] {
        RESET,
        READY,
        UPLOAD,
        CONV1,
        POOL1,
        CONV2,
        POOL2,
        FULLY_CONNECTED,
        COMPLETE
    } stage_t;

    stage_t processing_stage = RESET;

    integer i;
    integer checked;
    integer elapsed;
    integer handle;

    string image_file;
    string score_file;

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

    // Human-readable stage indicator for simulation only.
    always @(posedge clk) begin
        #1;

        if (!resetn)
            processing_stage = RESET;
        else if (done || result_valid)
            processing_stage = COMPLETE;
        else if (dut.p2_done)
            processing_stage = FULLY_CONNECTED;
        else if (dut.c2_done)
            processing_stage = POOL2;
        else if (dut.p1_done)
            processing_stage = CONV2;
        else if (dut.c1_done)
            processing_stage = POOL1;
        else if (start)
            processing_stage = CONV1;
        else if (pixel_we)
            processing_stage = UPLOAD;
        else if (processing_stage == RESET)
            processing_stage = READY;
    end

    initial begin
        image_file = $sformatf(
            "vectors/digit_%0d/pixels.mem", IMAGE_DIGIT
        );

        score_file = $sformatf(
            "vectors/digit_%0d/scores.mem", IMAGE_DIGIT
        );

        handle = $fopen(image_file, "r");
        if (handle == 0)
            $fatal(1, "Missing %s", image_file);
        $fclose(handle);

        handle = $fopen(score_file, "r");
        if (handle == 0)
            $fatal(1, "Missing %s", score_file);
        $fclose(handle);

        $readmemh(image_file, pixels);
        $readmemh(score_file, golden);

        expected_digit = 0;

        for (i = 1; i < 10; i = i + 1)
            if (golden[i] > golden[expected_digit])
                expected_digit = i;

        $display("INPUT IMAGE: vectors/digit_%0d/image.png",
                 IMAGE_DIGIT);
        $display("True image label: %0d", IMAGE_DIGIT);
        $display("Expected model prediction: %0d", expected_digit);

        repeat (3) @(negedge clk);
        resetn = 1;

        // Leave a visible gap before upload.
        repeat (100) @(negedge clk);

        for (i = 0; i < 784; i = i + 1) begin
            @(negedge clk);
            pixel_we = 1;
            pixel_addr = i;
            pixel_data = pixels[i];

            @(posedge clk);
            #1;
            pixels_uploaded = i + 1;
        end

        @(negedge clk);
        pixel_we = 0;

        // Separate upload and computation visually.
        repeat (20) @(negedge clk);
        start = 1;

        @(negedge clk);
        start = 0;

        checked = 0;
        elapsed = 0;

        while (!done && elapsed < 300000) begin
            @(posedge clk);
            #2;
            elapsed = elapsed + 1;

            if (score_valid) begin
                if (checked >= 10)
                    $fatal(1, "Too many scores");

                if (score_addr !== checked[3:0])
                    $fatal(1, "Score address mismatch");

                if (score_data !== golden[checked])
                    $fatal(
                        1,
                        "Class %0d: expected %0d got %0d",
                        checked, golden[checked], score_data
                    );

                $display(
                    "Class %0d score = %0d",
                    score_addr, score_data
                );

                checked = checked + 1;
            end
        end

        if (!done)
            $fatal(1, "CNN timeout");

        if (checked != 10)
            $fatal(1, "Incorrect score count");

        if (prediction !== expected_digit[3:0])
            $fatal(1, "Prediction mismatch");

        if (busy !== 1'b0)
            $fatal(1, "busy remained asserted");

        predicted_digit = prediction;
        inference_cycles = cycles;
        result_valid = 1;
        test_pass = 1;

        $display("");
        $display("========== DEMONSTRATION PASSED ==========");
        $display("Input image label : %0d", IMAGE_DIGIT);
        $display("Expected digit    : %0d", expected_digit);
        $display("FPGA RTL prediction: %0d", predicted_digit);
        $display("Matching scores   : %0d / 10", checked);
        $display("Inference cycles  : %0d", inference_cycles);
        $display("==========================================");

        // Keep the final result visible for 20 us.
        repeat (2000) @(posedge clk);

        $stop;
    end

endmodule