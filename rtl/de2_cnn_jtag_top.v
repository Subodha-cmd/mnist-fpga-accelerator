module de2_cnn_jtag_top (
    input  wire       CLOCK_50,
    output wire [3:0] LEDR,
    output wire [1:0] LEDG
);

    reg [15:0] reset_pipe = 0;

    always @(posedge CLOCK_50)
        reset_pipe <= {reset_pipe[14:0], 1'b1};

    wire resetn = &reset_pipe;

    localparam READ_DATA    = 3'd0;
    localparam CHECK_DATA   = 3'd1;
    localparam READ_CONTROL = 3'd2;
    localparam CHECK_SPACE  = 3'd3;
    localparam WRITE_DATA   = 3'd4;
    localparam WAIT_CNN     = 3'd5;

    localparam AFTER_RX     = 2'd0;
    localparam AFTER_START  = 2'd1;
    localparam AFTER_RESULT = 2'd2;

    reg [2:0] state;
    reg [1:0] after_tx;

    reg [31:0] read_value;
    reg [7:0] tx_byte;

    reg receiving_image;
    reg [9:0] pixel_count;
    reg [4:0] chunk_count;
    reg [15:0] checksum;

    reg pixel_we;
    reg [15:0] pixel_addr;
    reg [7:0] pixel_data;
    reg cnn_start;

    wire cnn_busy;
    wire cnn_done;
    wire [31:0] cnn_cycles;
    wire [3:0] cnn_prediction;

    reg [3:0] result;
    reg [31:0] result_cycles;
    reg [3:0] packet_index;

    reg complete;
    reg image_received;

    assign LEDR = result;
    assign LEDG[0] = complete;
    assign LEDG[1] = image_received;

    cnn_core core (
        .clk(CLOCK_50),
        .resetn(resetn),
        .start(cnn_start),

        .pixel_we(pixel_we),
        .pixel_addr(pixel_addr),
        .pixel_data(pixel_data),

        .busy(cnn_busy),
        .done(cnn_done),
        .cycles(cnn_cycles),
        .prediction(cnn_prediction),

        .score_valid(),
        .score_addr(),
        .score_data()
    );

    wire reading =
        (state == READ_DATA) || (state == READ_CONTROL);

    wire writing = (state == WRITE_DATA);

    wire [31:0] uart_readdata;
    wire uart_waitrequest;

    jtag_link uart (
        .clk_clk(CLOCK_50),
        .reset_reset_n(resetn),

        .uart_chipselect(resetn && (reading || writing)),
        .uart_address(state == READ_CONTROL),
        .uart_read_n(!(resetn && reading)),
        .uart_readdata(uart_readdata),
        .uart_write_n(!(resetn && writing)),
        .uart_writedata({24'b0, tx_byte}),
        .uart_waitrequest(uart_waitrequest)
    );

    // Result packet:
    // D, prediction, cycles[4 little-endian bytes],
    // input checksum[2 little-endian bytes].
    function [7:0] packet_byte;
        input [3:0] index;
        begin
            case (index)
                0: packet_byte = 8'h44;
                1: packet_byte = {4'b0, result};
                2: packet_byte = result_cycles[7:0];
                3: packet_byte = result_cycles[15:8];
                4: packet_byte = result_cycles[23:16];
                5: packet_byte = result_cycles[31:24];
                6: packet_byte = checksum[7:0];
                7: packet_byte = checksum[15:8];
                default: packet_byte = 0;
            endcase
        end
    endfunction

    always @(posedge CLOCK_50) begin
        if (!resetn) begin
            state <= READ_DATA;
            after_tx <= AFTER_RX;

            read_value <= 0;
            tx_byte <= 0;

            receiving_image <= 0;
            pixel_count <= 0;
            chunk_count <= 0;
            checksum <= 0;

            pixel_we <= 0;
            pixel_addr <= 0;
            pixel_data <= 0;
            cnn_start <= 0;

            result <= 0;
            result_cycles <= 0;
            packet_index <= 0;

            complete <= 0;
            image_received <= 0;
        end else begin
            pixel_we <= 0;
            cnn_start <= 0;

            case (state)
                READ_DATA: begin
                    if (!uart_waitrequest) begin
                        read_value <= uart_readdata;
                        state <= CHECK_DATA;
                    end
                end

                CHECK_DATA: begin
                    if (!read_value[15]) begin
                        state <= READ_DATA;

                    end else if (receiving_image) begin
                        // Write one original unsigned 8-bit pixel.
                        pixel_we <= 1;
                        pixel_addr <= {6'b0, pixel_count};
                        pixel_data <= read_value[7:0];

                        checksum <= checksum
                            + {8'b0, read_value[7:0]};

                        if (pixel_count == 783) begin
                            receiving_image <= 0;
                            image_received <= 1;
                            chunk_count <= 0;

                            tx_byte <= 8'h41; // A: chunk accepted
                            after_tx <= AFTER_START;
                            state <= READ_CONTROL;

                        end else begin
                            pixel_count <= pixel_count + 1'b1;

                            if (chunk_count == 31) begin
                                chunk_count <= 0;
                                tx_byte <= 8'h41;
                                after_tx <= AFTER_RX;
                                state <= READ_CONTROL;
                            end else begin
                                chunk_count <= chunk_count + 1'b1;
                                state <= READ_DATA;
                            end
                        end

                    end else begin
                        case (read_value[7:0])
                            8'h50: begin // P: ping
                                tx_byte <= 8'h4b; // K
                                after_tx <= AFTER_RX;
                                state <= READ_CONTROL;
                            end

                            8'h49: begin // I: begin image
                                receiving_image <= 1;
                                pixel_count <= 0;
                                chunk_count <= 0;
                                checksum <= 0;

                                complete <= 0;
                                image_received <= 0;

                                tx_byte <= 8'h52; // R: ready
                                after_tx <= AFTER_RX;
                                state <= READ_CONTROL;
                            end

                            default:
                                state <= READ_DATA;
                        endcase
                    end
                end

                READ_CONTROL: begin
                    if (!uart_waitrequest) begin
                        read_value <= uart_readdata;
                        state <= CHECK_SPACE;
                    end
                end

                CHECK_SPACE: begin
                    if (read_value[31:16] != 0)
                        state <= WRITE_DATA;
                    else
                        state <= READ_CONTROL;
                end

                WRITE_DATA: begin
                    if (!uart_waitrequest) begin
                        case (after_tx)
                            AFTER_RX:
                                state <= READ_DATA;

                            AFTER_START: begin
                                cnn_start <= 1;
                                state <= WAIT_CNN;
                            end

                            AFTER_RESULT: begin
                                if (packet_index == 7) begin
                                    state <= READ_DATA;
                                end else begin
                                    packet_index <= packet_index + 1'b1;
                                    tx_byte <= packet_byte(
                                        packet_index + 1'b1
                                    );
                                    state <= READ_CONTROL;
                                end
                            end

                            default:
                                state <= READ_DATA;
                        endcase
                    end
                end

                WAIT_CNN: begin
                    if (cnn_done) begin
                        result <= cnn_prediction;
                        result_cycles <= cnn_cycles;
                        complete <= 1;

                        packet_index <= 0;
                        tx_byte <= 8'h44; // D: result packet
                        after_tx <= AFTER_RESULT;
                        state <= READ_CONTROL;
                    end
                end

                default:
                    state <= READ_DATA;
            endcase
        end
    end

endmodule