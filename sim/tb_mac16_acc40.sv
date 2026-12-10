`timescale 1ns/1ps

module tb_mac16_acc40;

    reg clk = 1'b0;
    always #5 clk = ~clk;

    reg resetn = 1'b0;
    reg load = 1'b0;
    reg enable = 1'b0;

    reg signed [39:0] initial_value = 40'sd0;
    reg signed [15:0] a = 16'sd0;
    reg signed [15:0] b = 16'sd0;

    wire signed [39:0] accumulator;

    integer checks = 0;

    mac16_acc40 dut (
        .clk           (clk),
        .resetn        (resetn),
        .load          (load),
        .initial_value (initial_value),
        .enable        (enable),
        .a             (a),
        .b             (b),
        .accumulator   (accumulator)
    );

    task check_value;
        input signed [39:0] expected;
        begin
            if (accumulator !== expected) begin
                $fatal(
                    1,
                    "FAIL: expected %0d, got %0d",
                    expected,
                    accumulator
                );
            end

            checks = checks + 1;
            $display(
                "PASS check %0d: accumulator = %0d",
                checks,
                accumulator
            );
        end
    endtask

    task step;
        input load_value;
        input enable_value;
        input signed [39:0] seed_value;
        input signed [15:0] a_value;
        input signed [15:0] b_value;
        input signed [39:0] expected;

        begin
            @(negedge clk);
            load = load_value;
            enable = enable_value;
            initial_value = seed_value;
            a = a_value;
            b = b_value;

            @(posedge clk);
            #1;
            check_value(expected);
        end
    endtask

    initial begin
        // Reset.
        repeat (2) @(posedge clk);
        #1;
        check_value(40'sd0);

        @(negedge clk);
        resetn = 1'b1;

        // Load a bias representing 1.0 at scale 65536.
        step(1, 0, 40'sd65536, 0, 0, 40'sd65536);

        // Positive product: 256 * 128 = 32768.
        step(0, 1, 0, 16'sd256, 16'sd128, 40'sd98304);

        // Negative product: -256 * 128 = -32768.
        step(0, 1, 0, -16'sd256, 16'sd128, 40'sd65536);

        // Another signed product: -160 * 167 = -26720.
        step(0, 1, 0, -16'sd160, 16'sd167, 40'sd38816);

        // Disabled accumulator must hold its value.
        step(0, 0, 0, 16'sd100, 16'sd100, 40'sd38816);

        // Load has priority over accumulation.
        step(1, 1, -40'sd123, 16'sd16, 16'sd16, -40'sd123);

        // Verify accumulation beyond the signed 32-bit range.
        step(1, 0, 40'sd2147483640, 0, 0, 40'sd2147483640);

        step(
            0, 1, 0,
            16'sh8000, 16'sh8000,
            40'sd3221225464
        );

        // Verify a large negative product is sign-extended.
        step(1, 0, 0, 0, 0, 0);

        step(
            0, 1, 0,
            16'sh8000, 16'sh7fff,
            -40'sd1073709056
        );

        @(negedge clk);
        resetn = 1'b0;

        @(posedge clk);
        #1;
        check_value(40'sd0);

        $display("ALL %0d MAC CHECKS PASSED", checks);
        $stop;
    end

endmodule