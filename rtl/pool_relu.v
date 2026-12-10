module pool_relu #(
    parameter IN_SIZE = 24,
    parameter CHANNELS = 3
) (
    input  wire               clk,
    input  wire               resetn,
    input  wire               start,

    input  wire               input_we,
    input  wire [15:0]        input_addr,
    input  wire signed [15:0] input_data,

    output reg                busy,
    output reg                done,

    output reg                output_valid,
    output reg [15:0]         output_addr,
    output reg signed [15:0]  output_data
);

    localparam OUT_SIZE = IN_SIZE / 2;
    localparam INPUT_COUNT = CHANNELS * IN_SIZE * IN_SIZE;

    localparam IDLE    = 3'd0;
    localparam INIT    = 3'd1;
    localparam READ    = 3'd2;
    localparam COMPARE = 3'd3;
    localparam EMIT    = 3'd4;
    localparam FINISH  = 3'd5;

    reg [2:0] state;
    reg [7:0] channel, oy, ox;
    reg [1:0] tap;

    reg signed [15:0] maximum;
    reg signed [15:0] input_q;

    (* ramstyle = "M9K" *)
    reg signed [15:0] input_memory [0:INPUT_COUNT-1];

    wire [15:0] read_address;

    // tap 0,1,2,3 selects top-left, top-right,
    // bottom-left, bottom-right.
    assign read_address =
        channel * IN_SIZE * IN_SIZE
        + (2 * oy + tap[1]) * IN_SIZE
        + 2 * ox + tap[0];

    // Synchronous RAM access without RAM reset.
    always @(posedge clk) begin
        input_q <= input_memory[read_address];

        if (resetn && input_we && !busy
            && input_addr < INPUT_COUNT)
            input_memory[input_addr] <= input_data;
    end

    always @(posedge clk) begin
        if (!resetn) begin
            state <= IDLE;
            busy <= 0;
            done <= 0;
            output_valid <= 0;
            output_addr <= 0;
            output_data <= 0;

            channel <= 0;
            oy <= 0;
            ox <= 0;
            tap <= 0;
            maximum <= 0;
        end else begin
            done <= 0;
            output_valid <= 0;

            case (state)
                IDLE: begin
                    if (start) begin
                        busy <= 1;
                        channel <= 0;
                        oy <= 0;
                        ox <= 0;
                        state <= INIT;
                    end
                end

                INIT: begin
                    // Starting at zero also implements ReLU.
                    maximum <= 16'sd0;
                    tap <= 0;
                    state <= READ;
                end

                READ:
                    state <= COMPARE;

                COMPARE: begin
                    if (input_q > maximum)
                        maximum <= input_q;

                    if (tap == 3) begin
                        state <= EMIT;
                    end else begin
                        tap <= tap + 1'b1;
                        state <= READ;
                    end
                end

                EMIT: begin
                    output_valid <= 1;
                    output_data <= maximum;
                    output_addr <=
                        channel * OUT_SIZE * OUT_SIZE
                        + oy * OUT_SIZE + ox;

                    if (ox == OUT_SIZE - 1) begin
                        ox <= 0;

                        if (oy == OUT_SIZE - 1) begin
                            oy <= 0;

                            if (channel == CHANNELS - 1) begin
                                state <= FINISH;
                            end else begin
                                channel <= channel + 1'b1;
                                state <= INIT;
                            end
                        end else begin
                            oy <= oy + 1'b1;
                            state <= INIT;
                        end
                    end else begin
                        ox <= ox + 1'b1;
                        state <= INIT;
                    end
                end

                FINISH: begin
                    busy <= 0;
                    done <= 1;
                    state <= IDLE;
                end

                default: begin
                    state <= IDLE;
                    busy <= 0;
                end
            endcase
        end
    end

endmodule