module cnn_core (
    input  wire              clk,
    input  wire              resetn,
    input  wire              start,

    input  wire              pixel_we,
    input  wire [15:0]       pixel_addr,
    input  wire [7:0]        pixel_data,

    output reg               busy,
    output reg               done,
    output reg [31:0]        cycles,

    output wire [3:0]        prediction,
    output wire              score_valid,
    output wire [3:0]        score_addr,
    output wire signed [39:0] score_data
);

    wire accepted_start = start && !busy;

    // Exact equivalent of round(pixel * 256 / 255).
    wire signed [15:0] pixel_q8;

    assign pixel_q8 =
        {8'b0, pixel_data}
        + ((pixel_data >= 8'd128) ? 16'd1 : 16'd0);

    wire c1_busy, c1_done, c1_valid;
    wire p1_busy, p1_done, p1_valid;
    wire c2_busy, c2_done, c2_valid;
    wire p2_busy, p2_done, p2_valid;
    wire fc_busy, fc_done;

    wire [15:0] c1_addr, p1_addr, c2_addr, p2_addr;
    wire signed [15:0] c1_data, p1_data, c2_data, p2_data;

    conv_layer #(
        .IN_SIZE(28),
        .IN_CHANNELS(1),
        .OUT_CHANNELS(3),
        .WEIGHT_FILE("exports/conv1_weight.mem"),
        .BIAS_FILE("exports/conv1_bias.mem")
    ) conv1 (
        .clk(clk),
        .resetn(resetn),
        .start(accepted_start),

        .input_we(pixel_we && !busy),
        .input_addr(pixel_addr),
        .input_data(pixel_q8),

        .busy(c1_busy),
        .done(c1_done),
        .output_valid(c1_valid),
        .output_addr(c1_addr),
        .output_data(c1_data)
    );

    pool_relu #(
        .IN_SIZE(24),
        .CHANNELS(3)
    ) pool1 (
        .clk(clk),
        .resetn(resetn),
        .start(c1_done),

        .input_we(c1_valid),
        .input_addr(c1_addr),
        .input_data(c1_data),

        .busy(p1_busy),
        .done(p1_done),
        .output_valid(p1_valid),
        .output_addr(p1_addr),
        .output_data(p1_data)
    );

    conv_layer #(
        .IN_SIZE(12),
        .IN_CHANNELS(3),
        .OUT_CHANNELS(3),
        .WEIGHT_FILE("exports/conv2_weight.mem"),
        .BIAS_FILE("exports/conv2_bias.mem")
    ) conv2 (
        .clk(clk),
        .resetn(resetn),
        .start(p1_done),

        .input_we(p1_valid),
        .input_addr(p1_addr),
        .input_data(p1_data),

        .busy(c2_busy),
        .done(c2_done),
        .output_valid(c2_valid),
        .output_addr(c2_addr),
        .output_data(c2_data)
    );

    pool_relu #(
        .IN_SIZE(8),
        .CHANNELS(3)
    ) pool2 (
        .clk(clk),
        .resetn(resetn),
        .start(c2_done),

        .input_we(c2_valid),
        .input_addr(c2_addr),
        .input_data(c2_data),

        .busy(p2_busy),
        .done(p2_done),
        .output_valid(p2_valid),
        .output_addr(p2_addr),
        .output_data(p2_data)
    );

    fc_layer classifier (
        .clk(clk),
        .resetn(resetn),
        .start(p2_done),

        .input_we(p2_valid),
        .input_addr(p2_addr),
        .input_data(p2_data),

        .busy(fc_busy),
        .done(fc_done),
        .score_valid(score_valid),
        .score_addr(score_addr),
        .score_data(score_data),
        .prediction(prediction)
    );

    // Count clocks from accepting start through completion.
    // Image upload time is excluded.
    always @(posedge clk) begin
        if (!resetn) begin
            busy <= 0;
            done <= 0;
            cycles <= 0;
        end else begin
            done <= 0;

            if (accepted_start) begin
                busy <= 1;
                cycles <= 0;
            end else if (busy) begin
                cycles <= cycles + 1'b1;

                if (fc_done) begin
                    busy <= 0;
                    done <= 1;
                end
            end
        end
    end

endmodule