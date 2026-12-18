package com.pdfediter.pdfmanager.pdftool.pdfutils.presentation.ui.screens

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.provider.Settings
import android.speech.RecognizerIntent
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.hilt.navigation.compose.hiltViewModel
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import com.pdfediter.pdfmanager.pdftool.pdfutils.agent.PdfToolExecutor
import com.pdfediter.pdfmanager.pdftool.pdfutils.presentation.viewmodel.AgentMessage
import com.pdfediter.pdfmanager.pdftool.pdfutils.presentation.viewmodel.AgentRole
import com.pdfediter.pdfmanager.pdftool.pdfutils.presentation.viewmodel.AgentViewModel
import java.io.File

/** Phase 1 test screen for the PDF Agent. Reachable from Home in debug builds only. */
@Composable
fun AgentScreen(
    onNavigateBack: () -> Unit,
    viewModel: AgentViewModel = hiltViewModel()
) {
    val ui by viewModel.ui.collectAsState()
    val context = LocalContext.current
    val pick = rememberPdfPicker(viewModel::onPdfSelected)
    var input by remember { mutableStateOf("") }
    val listState = rememberLazyListState()

    var showBackend by remember { mutableStateOf(false) }
    var backendIsServer by remember { mutableStateOf(viewModel.settings.useServer) }

    // Voice typing through the phone's own speech recogniser: no microphone permission for this app.
    val voice = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        val spoken = result.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()
        if (result.resultCode == Activity.RESULT_OK && !spoken.isNullOrBlank()) {
            input = if (input.isBlank()) spoken else input.trimEnd() + " " + spoken
        }
    }

    // The agent's open_pdf tool only records the request; the screen is what can start the viewer.
    LaunchedEffect(ui.openRequest) {
        ui.openRequest?.let {
            openLocation(context, it)
            viewModel.onOpenHandled()
        }
    }

    // The user grants "All files access" in system Settings, so re-check every time they come back.
    var canSearchPhone by remember { mutableStateOf(PdfToolExecutor.canSearchStorage()) }
    val lifecycleOwner = LocalLifecycleOwner.current
    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) canSearchPhone = PdfToolExecutor.canSearchStorage()
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    LaunchedEffect(ui.messages.size) {
        if (ui.messages.isNotEmpty()) listState.animateScrollToItem(ui.messages.size - 1)
    }

    ToolScaffold(title = "AI Agent (beta)", onNavigateBack = onNavigateBack, scrollable = false) {
        PdfPickCard(ui.pdfName, pick, compact = true)
        TextButton(onClick = { showBackend = true }, enabled = !ui.busy) {
            Text(if (backendIsServer) "Brain: server" else "Brain: Gemini direct", fontSize = 13.sp)
        }
        if (!canSearchPhone && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            Spacer(Modifier.height(8.dp))
            TextButton(onClick = {
                val intent = Intent(
                    Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                    Uri.parse("package:" + context.packageName)
                )
                try {
                    context.startActivity(intent)
                } catch (e: Exception) {
                    context.startActivity(Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION))
                }
            }) { Text("Allow file search (lets the agent find PDFs on this phone)") }
        }
        Spacer(Modifier.height(12.dp))

        LazyColumn(
            state = listState,
            modifier = Modifier.weight(1f).fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            if (ui.messages.isEmpty()) {
                item {
                    Text(
                        if (ui.pdfName == null) "Select a PDF, or ask me to find one: \"insurance wali pdf dhundo jisme android developer likha ho\""
                        else "Try: \"page 2 se 4 nikalo aur compress karo\"",
                        fontSize = 14.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }
            items(ui.messages) { message ->
                MessageRow(message) { file ->
                    openLocation(context, file.absolutePath)
                }
            }
            if (ui.busy) {
                item { Text("Working...", fontSize = 13.sp, color = MaterialTheme.colorScheme.onSurfaceVariant) }
            }
        }

        Spacer(Modifier.height(12.dp))
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            OutlinedTextField(
                value = input,
                onValueChange = { input = it },
                modifier = Modifier.weight(1f),
                placeholder = { Text("What should I do with this PDF?") },
                enabled = !ui.busy,
                maxLines = 3
            )
            Spacer(Modifier.width(4.dp))
            TextButton(
                enabled = !ui.busy,
                onClick = {
                    val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
                        .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                        // en-IN writes Hinglish in Latin letters, which is how the commands are typed.
                        .putExtra(RecognizerIntent.EXTRA_LANGUAGE, "en-IN")
                        .putExtra(RecognizerIntent.EXTRA_PROMPT, "Bolo, PDF ke saath kya karna hai")
                    try {
                        voice.launch(intent)
                    } catch (e: Exception) {
                        Toast.makeText(context, "Voice typing is not available on this phone", Toast.LENGTH_SHORT).show()
                    }
                }
            ) { Text("\uD83C\uDFA4", fontSize = 20.sp) }
            Button(
                onClick = {
                    viewModel.send(input)
                    input = ""
                },
                enabled = !ui.busy && input.isNotBlank()
            ) { Text("Send") }
        }
    }

    ui.passwordPrompt?.let { PasswordDialog(it, viewModel::onPassword) }

    if (showBackend) {
        BackendDialog(
            useServer = viewModel.settings.useServer,
            url = viewModel.settings.serverUrl,
            token = viewModel.settings.serverToken,
            onDismiss = { showBackend = false },
            onSave = { useServer, url, token ->
                viewModel.settings.useServer = useServer
                viewModel.settings.serverUrl = url
                viewModel.settings.serverToken = token
                backendIsServer = useServer
                showBackend = false
                viewModel.onBackendChanged()
            }
        )
    }
}

/** Opens a picked PDF (content://) or a file path in the phone's PDF viewer. Never throws. */
private fun openLocation(context: Context, location: String) {
    try {
        if (location.startsWith("content://")) {
            context.startActivity(
                Intent(Intent.ACTION_VIEW)
                    .setDataAndType(Uri.parse(location), "application/pdf")
                    .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            )
        } else {
            // FileProvider throws for a folder it is not configured for.
            openPdf(context, File(location))
        }
    } catch (e: Exception) {
        Toast.makeText(context, "Cannot open this file from here", Toast.LENGTH_SHORT).show()
    }
}

@Composable
private fun MessageRow(message: AgentMessage, onOpen: (File) -> Unit) {
    val colors = MaterialTheme.colorScheme
    val (background, foreground) = when (message.role) {
        AgentRole.USER -> colors.primaryContainer to colors.onPrimaryContainer
        AgentRole.AGENT -> colors.surface to colors.onSurface
        AgentRole.STEP -> colors.surfaceVariant to colors.onSurfaceVariant
        AgentRole.ERROR -> colors.errorContainer to colors.onErrorContainer
    }
    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(14.dp),
        colors = CardDefaults.cardColors(containerColor = background)
    ) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 10.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(
                message.text,
                modifier = Modifier.weight(1f),
                fontSize = if (message.role == AgentRole.STEP) 13.sp else 15.sp,
                fontWeight = if (message.role == AgentRole.USER) FontWeight.SemiBold else FontWeight.Normal,
                color = foreground
            )
            message.file?.let { file -> TextButton(onClick = { onOpen(file) }) { Text("Open") } }
        }
    }
}

/** Chooses where the agent's brain runs. The server address and token are for the development server. */
@Composable
private fun BackendDialog(
    useServer: Boolean,
    url: String,
    token: String,
    onDismiss: () -> Unit,
    onSave: (Boolean, String, String) -> Unit
) {
    var server by remember { mutableStateOf(useServer) }
    var address by remember { mutableStateOf(url) }
    var secret by remember { mutableStateOf(token) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Where the agent thinks") },
        text = {
            Column {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Switch(checked = server, onCheckedChange = { server = it })
                    Spacer(Modifier.width(10.dp))
                    Text(if (server) "Agent server" else "Gemini direct (Firebase)", fontSize = 14.sp)
                }
                if (server) {
                    Spacer(Modifier.height(12.dp))
                    OutlinedTextField(value = address, onValueChange = { address = it }, singleLine = true,
                        label = { Text("Server address") })
                    Spacer(Modifier.height(8.dp))
                    OutlinedTextField(value = secret, onValueChange = { secret = it }, singleLine = true,
                        label = { Text("Server token") }, visualTransformation = PasswordVisualTransformation())
                    Spacer(Modifier.height(8.dp))
                    Text("The prompt and tool list come from the server. Tools still run on this phone.",
                        fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        },
        confirmButton = { TextButton(onClick = { onSave(server, address, secret) }) { Text("Save") } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } }
    )
}

/** The password goes from this dialog to the PDF code. It is never sent to the model. */
@Composable
private fun PasswordDialog(reason: String, onResult: (String?) -> Unit) {
    var password by remember { mutableStateOf("") }
    AlertDialog(
        onDismissRequest = { onResult(null) },
        title = { Text("Password") },
        text = {
            Column {
                Text(reason, fontSize = 14.sp)
                Spacer(Modifier.height(12.dp))
                OutlinedTextField(
                    value = password,
                    onValueChange = { password = it },
                    singleLine = true,
                    visualTransformation = PasswordVisualTransformation(),
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password)
                )
            }
        },
        confirmButton = { TextButton(onClick = { onResult(password) }, enabled = password.isNotEmpty()) { Text("OK") } },
        dismissButton = { TextButton(onClick = { onResult(null) }) { Text("Cancel") } }
    )
}
