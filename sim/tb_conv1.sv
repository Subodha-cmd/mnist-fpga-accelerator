`timescale 1ns/1ps

module tb_conv1;

    reg clk = 1'b0;
    always #5 clk = ~clk;

    reg resetn = 1'b0;
    reg start = 1'b0;

    reg input_we = 1'b0;
    reg [15:0] input_addr = 0;
    reg signed [15:0] input_data = 0;

    wire busy;
    wire done;
    wire output_valid;
    wire [15:0] output_addr;
    wire signed [15:0] output_data;

    reg signed [15:0] image [0:783];
    reg signed [15:0] golden [0:1727];

    integer digit;
    integer total_checked = 0;

    conv_layer dut (
        .clk          (clk),
        .resetn       (resetn),
        .start        (start),
        .input_we     (input_we),
        .input_addr   (input_addr),
        .input_data   (input_data),
        .busy         (busy),
        .done         (done),
        .output_valid (output_valid),
        .output_addr  (output_addr),
        .output_data  (output_data)
    );

    task run_image;
        input integer digit_number;

        integer i;
        integer checked;
        integer cycles;
        integer file_handle;

        string input_file;
        string golden_file;

        begin
            input_file = $sformatf(
                "vectors/digit_%0d/input_q8.mem",
                digit_number
            );

            golden_file = $sformatf(
                "vectors/digit_%0d/conv1.mem",
                digit_number
            );

            file_handle = $fopen(input_file, "r");
            if (file_handle == 0)
                $fatal(1, "Missing file: %s", input_file);
            $fclose(file_handle);

            file_handle = $fopen(golden_file, "r");
            if (file_handle == 0)
                $fatal(1, "Missing file: %s", golden_file);
            $fclose(file_handle);

            $readmemh(input_file, image);
            $readmemh(golden_file, golden);

            // Upload the complete image before starting.
            for (i = 0; i < 784; i = i + 1) begin
                @(negedge clk);
                input_we = 1'b1;
                input_addr = i;
                input_data = image[i];
            end

            @(negedge clk);
            input_we = 1'b0;
            start = 1'b1;

            @(negedge clk);
            start = 1'b0;

            checked = 0;
            cycles = 0;

            while (!done && cycles < 200000) begin
                @(posedge clk);
                #1;

                cycles = cycles + 1;

                if (output_valid) begin
                    if (checked >= 1728)
                        $fatal(1, "Too many Conv1 outputs");

                    if (output_addr !== checked[15:0])
                        $fatal(
                            1,
                            "Address mismatch: expected %0d got %0d",
                            checked,
                            output_addr
                        );

                    if (output_data !== golden[checked])
                        $fatal(
                            1,
                            "Digit %0d, output %0d: expected %0d got %0d",
                            digit_number,
                            checked,
                            golden[checked],
                            output_data
                        );

                    checked = checked + 1;
                end
            end

            if (!done)
                $fatal(1, "Conv1 timeout");

            if (checked != 1728)
                $fatal(
                    1,
                    "Expected 1728 outputs, received %0d",
                    checked
                );

            if (busy !== 1'b0)
                $fatal(1, "busy remained asserted after completion");

            total_checked = total_checked + checked;

            $display(
                "PASS digit %0d: all %0d Conv1 outputs matched",
                digit_number,
                checked
            );
        end
    endtask

    initial begin
        repeat (3) @(negedge clk);
        resetn = 1'b1;

        // Consecutive images without resetting the accelerator.
        for (digit = 0; digit < 10; digit = digit + 1)
            run_image(digit);

        $display(
            "ALL CONV1 TESTS PASSED: %0d values checked",
            total_checked
        );
        $stop;
    end

endmodule