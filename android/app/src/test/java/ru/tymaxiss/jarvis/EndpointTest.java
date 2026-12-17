package ru.tymaxiss.jarvis;

import static org.junit.Assert.*;

import org.junit.Test;

import java.net.InetAddress;

public class EndpointTest {
    private static final String PIN = "0123456789abcdef".repeat(4);
    private static final String KEY = "abc_-A5".repeat(6) + "b";

    private String qr(String host) {
        return "jarvis1|" + host + "|47821|" + PIN + "|" + KEY;
    }

    @Test public void acceptsOnlyVersionedPrivateIpv4AndValidPinAndKey() {
        for (String host : new String[]{"192.168.11.34", "10.0.2.2", "172.16.99.1", "172.31.254.254"}) {
            Endpoint pc = Endpoint.parse(qr(host));
            assertEquals(host, pc.ip.getHostAddress());
            assertEquals(PIN, pc.fingerprint);
            assertEquals(qr(host), pc.withToken(KEY));
            assertFalse(pc.toString().contains(KEY));
        }
        for (String host : new String[]{"", "example.net", "192.168.3.2:443", "172.15.0.1",
                "127.0.0.1", "192.0.2.1", "169.254.2.3", "172.32.0.1", "10.0.0.256", "0.0.0.0",
                "10.0.0.-1", "010.0.0.1", "10.1", "167772161", "::ffff:10.0.0.1", "8.8.8.8"}) {
            assertThrows(host, IllegalArgumentException.class, () -> Endpoint.parse(qr(host)));
        }
        String good = qr("10.0.2.2");
        for (String value : new String[]{null, "", good + "|", good.replace("jarvis1", "jarvis2"),
                good.replace("47821", "443"), good.replace(PIN, PIN.toUpperCase()),
                good.replace(PIN, ""), good.replace(KEY, ""), good.replace(KEY, "!".repeat(43))}) {
            assertThrows(IllegalArgumentException.class, () -> Endpoint.parse(value));
        }
    }

    @Test public void onlyDirectPeersCanConnect() throws Exception {
        InetAddress me = InetAddress.getByName("192.168.20.100");
        assertTrue(Endpoint.parse(qr("192.168.20.35")).reachableFrom(me, 24));
        for (String other : new String[]{"192.168.20.0", "192.168.20.100", "192.168.20.255",
                "192.168.21.95", "10.0.2.2"}) {
            assertFalse(Endpoint.parse(qr(other)).reachableFrom(me, 24));
        }
        assertFalse(Endpoint.parse(qr("192.168.20.35")).reachableFrom(me, 8));
        assertFalse(Endpoint.parse(qr("192.168.20.35")).reachableFrom(me, 31));
        assertTrue(Endpoint.parse(qr("192.168.21.95")).reachableFrom(me, 23));
    }
}
