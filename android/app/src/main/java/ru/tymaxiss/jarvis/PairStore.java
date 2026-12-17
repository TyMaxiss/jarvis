package ru.tymaxiss.jarvis;

import android.content.Context;
import android.content.SharedPreferences;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;
import android.util.Base64;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.security.KeyStore;
import java.util.Arrays;

import javax.crypto.Cipher;
import javax.crypto.KeyGenerator;
import javax.crypto.SecretKey;
import javax.crypto.spec.GCMParameterSpec;

/** Only the paired device's encrypted credentials persist. Never save a QR ticket or audio. */
final class PairStore {
    private static final String ALIAS = "jarvis-pc";
    private static final String KEYSTORE = "AndroidKeyStore";
    private final SharedPreferences prefs;

    PairStore(Context context) {
        prefs = context.getSharedPreferences(ALIAS, Context.MODE_PRIVATE);
    }

    private static SecretKey key() throws GeneralSecurityException, IOException {
        KeyStore store = KeyStore.getInstance(KEYSTORE);
        store.load(null);
        if (store.containsAlias(ALIAS)) return (SecretKey) store.getKey(ALIAS, null);
        KeyGenerator generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, KEYSTORE);
        generator.init(new KeyGenParameterSpec.Builder(ALIAS,
                KeyProperties.PURPOSE_ENCRYPT | KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE).build());
        return generator.generateKey();
    }

    void save(Endpoint pc, String token) throws GeneralSecurityException, IOException {
        Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
        cipher.init(Cipher.ENCRYPT_MODE, key());
        byte[] cipherText = cipher.doFinal(pc.withToken(token).getBytes(StandardCharsets.UTF_8));
        byte[] iv = cipher.getIV();
        byte[] bytes = Arrays.copyOf(iv, iv.length + cipherText.length);
        System.arraycopy(cipherText, 0, bytes, iv.length, cipherText.length);
        prefs.edit().putString("pc", Base64.encodeToString(bytes, Base64.NO_WRAP)).apply();
    }

    Endpoint load() {
        String encoded = prefs.getString("pc", null);
        if (encoded == null) return null;
        try {
            byte[] data = Base64.decode(encoded, Base64.NO_WRAP);
            Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
            cipher.init(Cipher.DECRYPT_MODE, key(), new GCMParameterSpec(128, data, 0, 12));
            return Endpoint.parse(new String(cipher.doFinal(data, 12, data.length - 12), StandardCharsets.UTF_8));
        } catch (GeneralSecurityException | IOException | RuntimeException ex) {
            forget();
            return null;
        }
    }

    void forget() {
        prefs.edit().clear().apply();
        try {
            KeyStore store = KeyStore.getInstance(KEYSTORE);
            store.load(null);
            store.deleteEntry(ALIAS);
        } catch (GeneralSecurityException | IOException ignored) {
            // The encrypted record has already been removed.
        }
    }
}
