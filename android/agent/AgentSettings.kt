package com.pdfediter.pdfmanager.pdftool.pdfutils.agent

import android.content.Context
import dagger.hilt.android.qualifiers.ApplicationContext
import javax.inject.Inject
import javax.inject.Singleton

/**
 * How to reach the PDF Agent server (the pdf-agent repo). The server owns the prompt, the tool
 * list and the model; the tools run on this phone.
 */
@Singleton
class AgentSettings @Inject constructor(@ApplicationContext context: Context) {

    private val prefs = context.getSharedPreferences("pdf_agent", Context.MODE_PRIVATE)

    /**
     * On the same Wi-Fi: http://<the computer's IP>:8000. Over USB, after
     * `adb reverse tcp:8000 tcp:8000`, the phone's 127.0.0.1:8000 is the computer's port 8000.
     */
    var serverUrl: String
        get() = prefs.getString("server_url", DEFAULT_URL) ?: DEFAULT_URL
        set(value) = prefs.edit().putString("server_url", value.trim().trimEnd('/')).apply()

    /** The AGENT_SERVER_TOKEN of the development server. Typed in by the developer, never hard-coded. */
    var serverToken: String
        get() = prefs.getString("server_token", "") ?: ""
        set(value) = prefs.edit().putString("server_token", value.trim()).apply()

    companion object {
        const val DEFAULT_URL = "http://127.0.0.1:8000"

        /** Whose daily limit a request counts against. Fixed, because this demo has no sign-in. */
        const val USER_ID = "android-demo"
    }
}
