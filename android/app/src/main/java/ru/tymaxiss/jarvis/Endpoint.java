package ru.tymaxiss.jarvis;

import java.net.InetAddress;
import java.net.UnknownHostException;

/** Numeric IPv4 only. Never resolve a name, URL or arbitrary port supplied by a QR code. */
final class Endpoint {
    static final int PORT = 47821;
    final InetAddress ip;
    final String fingerprint;
    final String secret;

    private Endpoint(InetAddress ip, String fingerprint, String secret) {
        this.ip = ip;
        this.fingerprint = fingerprint;
        this.secret = secret;
    }

    static Endpoint parse(String code) {
        if (code == null || code.length() > 150) throw new IllegalArgumentException();
        String[] parts = code.split("\\|", -1);
        if (parts.length != 5 || !parts[0].equals("jarvis1") || !parts[2].equals(String.valueOf(PORT))
                || !parts[3].matches("[0-9a-f]{64}") || !parts[4].matches("[a-zA-Z0-9_-]{43}")) {
            throw new IllegalArgumentException();
        }
        byte[] address = new byte[4];
        String[] octets = parts[1].split("\\.", -1);
        if (octets.length != 4) throw new IllegalArgumentException();
        for (int i = 0; i < 4; i++) {
            if (!octets[i].matches("0|[1-9][0-9]{0,2}")) throw new IllegalArgumentException();
            int number = Integer.parseInt(octets[i]);
            if (number > 255) throw new IllegalArgumentException();
            address[i] = (byte) number;
        }
        try {
            InetAddress ip = InetAddress.getByAddress(address);
            if (!ip.isSiteLocalAddress()) throw new IllegalArgumentException();
            return new Endpoint(ip, parts[3], parts[4]);
        } catch (UnknownHostException e) {
            throw new IllegalArgumentException(e);
        }
    }

    boolean reachableFrom(InetAddress local, int prefix) {
        if (!local.isSiteLocalAddress() || local.getAddress().length != 4 || local.equals(ip)
                || prefix > 30) return false;
        int first = ip.getAddress()[0] & 255;
        if (prefix < (first == 10 ? 8 : first == 172 ? 12 : 16)) return false;
        int target = asInt(ip);
        int host = -1 >>> prefix;
        int network = target & ~host;
        return network == (asInt(local) & ~host) && target != network && target != (network | host);
    }

    private static int asInt(InetAddress ip) {
        int value = 0;
        for (byte b : ip.getAddress()) value = (value << 8) | (b & 255);
        return value;
    }

    String withToken(String token) {
        if (!token.matches("[a-zA-Z0-9_-]{43}")) throw new IllegalArgumentException();
        return "jarvis1|" + ip.getHostAddress() + "|" + PORT + "|" + fingerprint + "|" + token;
    }
}
