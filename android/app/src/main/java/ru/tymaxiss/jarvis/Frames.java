package ru.tymaxiss.jarvis;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

final class Frames {
    static final int SAMPLES = 512;

    static String read(DataInputStream input) throws IOException {
        int length = input.readInt();
        if (length < 1 || length > 65536) throw new IOException("Invalid frame");
        byte[] data = new byte[length];
        input.readFully(data);
        if (data[0] != '{') throw new IOException("Expected JSON");
        return new String(data, StandardCharsets.UTF_8);
    }

    static void write(DataOutputStream output, byte[] payload) throws IOException {
        if (payload.length < 1 || payload.length > 4096) throw new IOException("Invalid frame");
        output.writeInt(payload.length);
        output.write(payload);
        output.flush();
    }

    static byte[] audio(int turn, short[] samples) {
        if (turn < 1 || samples.length != SAMPLES) throw new IllegalArgumentException();
        ByteBuffer data = ByteBuffer.allocate(5 + SAMPLES * 2);
        data.put((byte) 1).putInt(turn).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().put(samples);
        return data.array();
    }
}
