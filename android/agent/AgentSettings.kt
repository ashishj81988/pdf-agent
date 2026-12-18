package com.pdfediter.pdfmanager.pdftool.pdfutils.agent

import android.content.Context
import dagger.hilt.android.qualifiers.ApplicationContext
import javax.inject.Inject
import javax.inject.Singleton

/**
 * Where the agent's "brain" runs.
 *
 * Direct: the app talks to Gemini through Firebase AI Logic and ships the prompt and tool list itself.
 * Server: the app talks to the PDF Agent server (server/ in this repo), which owns the prompt, the
 * tool list and the model. The tools run on the phone in both modes.
 */
@Singleton
class AgentSettings @Inject constructor(@ApplicationContext context: Context) {

    private val prefs = context.getSharedPreferences("pdf_agent", Context.MODE_PRIVATE)

    var useServer: Boolean
        get() = prefs.getBoolean("use_server", false)
        set(value) = prefs.edit().putBoolean("use_server", value).apply()

    /** With `adb reverse tcp:8000 tcp:8000` the phone's 127.0.0.1:8000 is the computer's port 8000. */
    var serverUrl: String
        get() = prefs.getString("server_url", DEFAULT_URL) ?: DEFAULT_URL
        set(value) = prefs.edit().putString("server_url", value.trim().trimEnd('/')).apply()

    /** The AGENT_SERVER_TOKEN of the development server. Typed in by the developer, never hard-coded. */
    var serverToken: String
        get() = prefs.getString("server_token", "") ?: ""
        set(value) = prefs.edit().putString("server_token", value.trim()).apply()

    companion object {
        const val DEFAULT_URL = "http://127.0.0.1:8000"
    }
}
