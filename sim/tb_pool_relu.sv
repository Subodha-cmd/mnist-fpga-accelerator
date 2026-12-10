`timescale 1ns/1ps

module tb_pool_relu #(
    parameter SECOND_POOL = 0
);

    localparam IN_SIZE = SECOND_POOL ? 8 : 24;
    localparam OUT_SIZE = IN_SIZE / 2;
    localparam INPUT_COUNT = 3 * IN_SIZE * IN_SIZE;
    localparam OUTPUT_COUNT = 3 * OUT_SIZE * OUT_SIZE;

    reg clk = 0;
    always #5 clk = ~clk;

    reg resetn = 0;
    reg start = 0;
    reg input_we = 0;
    reg [15:0] input_addr = 0;
    reg signed [15:0] input_data = 0;

    wire busy, done, output_valid;
    wire [15:0] output_addr;
    wire signed [15:0] output_data;

    reg signed [15:0] source [0:INPUT_COUNT-1];
    reg signed [15:0] golden [0:OUTPUT_COUNT-1];

    integer digit;
    integer total_checked = 0;

    pool_relu #(
        .IN_SIZE(IN_SIZE),
        .CHANNELS(3)
    ) dut (
        .clk(clk),
        .resetn(resetn),
        .start(start),
        .input_we(input_we),
        .input_addr(input_addr),
        .input_data(input_data),
        .busy(busy),
        .done(done),
        .output_valid(output_valid),
        .output_addr(output_addr),
        .output_data(output_data)
    );

    task run_image;
        input integer digit_number;

        integer i, checked, cycles, handle;
        string input_file, golden_file;

        begin
            input_file = $sformatf(
                "vectors/digit_%0d/conv%0d.mem",
                digit_number, SECOND_POOL + 1
            );

            golden_file = $sformatf(
                "vectors/digit_%0d/pool%0d.mem",
                digit_number, SECOND_POOL + 1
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

            for (i = 0; i < INPUT_COUNT; i = i + 1) begin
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

                if (output_valid) begin
                    if (checked >= OUTPUT_COUNT)
                        $fatal(1, "Too many outputs");

                    if (output_addr !== checked[15:0])
                        $fatal(1, "Output address mismatch");

                    if (output_data !== golden[checked])
                        $fatal(
                            1,
                            "Pool%0d digit %0d output %0d: expected %0d got %0d",
                            SECOND_POOL + 1,
                            digit_number,
                            checked,
                            golden[checked],
                            output_data
                        );

                    checked = checked + 1;
                end
            end

            if (!done)
                $fatal(1, "Pooling timeout");

            if (checked != OUTPUT_COUNT)
                $fatal(1, "Incorrect output count");

            if (busy !== 1'b0)
                $fatal(1, "busy remained asserted");

            total_checked = total_checked + checked;

            $display(
                "PASS Pool%0d digit %0d: %0d outputs matched",
                SECOND_POOL + 1, digit_number, checked
            );
        end
    endtask

    initial begin
        repeat (3) @(negedge clk);
        resetn = 1;

        for (digit = 0; digit < 10; digit = digit + 1)
            run_image(digit);

        $display(
            "ALL POOL%0d TESTS PASSED: %0d values checked",
            SECOND_POOL + 1, total_checked
        );
        $stop;
    end

endmodule