package ru.tymaxiss.jarvis;

import android.content.Context;
import android.net.ConnectivityManager;
import android.net.LinkAddress;
import android.net.LinkProperties;
import android.net.Network;
import android.net.NetworkCapabilities;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.security.GeneralSecurityException;
import java.security.MessageDigest;
import java.security.cert.CertificateException;
import java.security.cert.X509Certificate;

import javax.net.ssl.SSLContext;
import javax.net.ssl.SSLSocket;
import javax.net.ssl.TrustManager;
import javax.net.ssl.X509TrustManager;

final class Lan {
    static final class NoWifi extends IOException {}

    @SuppressWarnings("deprecation") // One-shot query for a directly connected Wi-Fi, including an offline LAN.
    static Network wifi(Context context, Endpoint pc) throws NoWifi {
        ConnectivityManager manager = context.getSystemService(ConnectivityManager.class);
        if (manager == null) throw new NoWifi();
        for (Network network : manager.getAllNetworks()) {
            NetworkCapabilities caps = manager.getNetworkCapabilities(network);
            LinkProperties props = manager.getLinkProperties(network);
            if (caps == null || props == null || !caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
                    || !caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_VPN)) continue;
            for (LinkAddress local : props.getLinkAddresses()) {
                if (pc.reachableFrom(local.getAddress(), local.getPrefixLength())) return network;
            }
        }
        throw new NoWifi();
    }

    /** The QR code is the sole source of trust. Never accept a CA-signed replacement certificate. */
    @android.annotation.SuppressLint("CustomX509TrustManager") // Pin verification is exercised against a real TLS server.
    private static class Pinned implements X509TrustManager {
        private final byte[] pin = new byte[32];

        Pinned(String fingerprint) {
            for (int i = 0; i < pin.length; i++) {
                pin[i] = (byte) Integer.parseInt(fingerprint.substring(i * 2, i * 2 + 2), 16);
            }
        }

        public void checkClientTrusted(X509Certificate[] chain, String authType) throws CertificateException {
            throw new CertificateException();
        }

        public void checkServerTrusted(X509Certificate[] chain, String authType) throws CertificateException {
            if (chain == null || chain.length != 1) throw new CertificateException();
            try {
                byte[] digest = MessageDigest.getInstance("SHA-256").digest(chain[0].getEncoded());
                if (!MessageDigest.isEqual(pin, digest)) throw new CertificateException();
                chain[0].checkValidity();
                chain[0].verify(chain[0].getPublicKey());
            } catch (GeneralSecurityException ex) {
                throw new CertificateException(ex);
            }
        }

        public X509Certificate[] getAcceptedIssuers() {
            return new X509Certificate[0];
        }
    }

    static SSLSocket connect(Context context, Socket raw, Endpoint pc)
            throws IOException, GeneralSecurityException {
        Network network = wifi(context, pc);
        network.bindSocket(raw);
        raw.connect(new InetSocketAddress(pc.ip, Endpoint.PORT), 6000);
        raw.setTcpNoDelay(true);
        raw.setSoTimeout(12000);
        SSLContext ssl = SSLContext.getInstance("TLS");
        ssl.init(null, new TrustManager[]{new Pinned(pc.fingerprint)}, null);
        SSLSocket socket = (SSLSocket) ssl.getSocketFactory().createSocket(
                raw, pc.ip.getHostAddress(), Endpoint.PORT, true);
        socket.setSoTimeout(12000);
        socket.startHandshake();
        return socket;
    }
}
