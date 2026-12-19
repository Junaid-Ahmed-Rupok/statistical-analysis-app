package com.junaidahmed.statspro

import android.annotation.SuppressLint
import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Color
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.Message
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Base64
import android.view.View
import android.webkit.CookieManager
import android.webkit.RenderProcessGoneDetail
import android.webkit.URLUtil
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.ImageView
import android.widget.TextView
import androidx.activity.OnBackPressedCallback
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.isVisible
import androidx.webkit.WebViewCompat
import androidx.webkit.WebViewFeature
import com.google.android.material.button.MaterialButton
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.snackbar.Snackbar
import java.io.File
import java.io.InputStream
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

/**
 * StatsPro for Android.
 *
 * The app is a full-screen window around the StatsPro website (the Streamlit app, address set
 * at build time in app/build.gradle.kts). The analysis itself runs on the server, so the app
 * needs an internet connection.
 *
 * What the app adds to the website:
 * - an app icon, a splash screen and a "Opening StatsPro…" screen while the server starts
 * - a friendly offline screen that reloads by itself when the internet comes back
 * - CSV picking from the phone for the upload boxes
 * - downloads (PDF, Excel, CSV, Markdown, scripts, models) saved to the phone's Downloads,
 *   with an Open button
 * - links to other sites and email open in the phone's own apps
 * - Back asks twice before closing, because closing clears the analysis
 */
class MainActivity : AppCompatActivity() {

    private enum class Problem { OFFLINE, ERROR }

    private lateinit var root: View
    private lateinit var web: WebView
    private lateinit var progress: LinearProgressIndicator
    private lateinit var loadingView: View
    private lateinit var problemView: View

    private val home: Uri = Uri.parse(BuildConfig.SITE_URL)
    private val homeHost: String = home.host!!.lowercase()
    private val main = Handler(Looper.getMainLooper())
    private val io = Executors.newSingleThreadExecutor()

    private var splashUp = true
    private var mainFrameFailed = false
    private var shownProblem: Problem? = null
    private var loadStarted = 0L
    private var lastBackPress = 0L
    private var webViewHinted = false
    private var fileCallback: ValueCallback<Array<Uri>>? = null
    private var networkCallback: ConnectivityManager.NetworkCallback? = null

    private val pickFiles = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        fileCallback?.onReceiveValue(pickedUris(result.resultCode, result.data))
        fileCallback = null
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        val splash = installSplashScreen()
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
        )
        super.onCreate(savedInstanceState)
        splash.setKeepOnScreenCondition { splashUp }
        setContentView(R.layout.activity_main)

        root = findViewById(R.id.root)
        web = findViewById(R.id.web)
        progress = findViewById(R.id.progress)
        loadingView = findViewById(R.id.loading)
        problemView = findViewById(R.id.problem)
        findViewById<MaterialButton>(R.id.try_again).setOnClickListener { reload() }

        // Keep the page clear of the status bar, the navigation bar and the keyboard.
        ViewCompat.setOnApplyWindowInsetsListener(root) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            val keyboard = insets.getInsets(WindowInsetsCompat.Type.ime())
            view.setPadding(bars.left, bars.top, bars.right, maxOf(bars.bottom, keyboard.bottom))
            WindowInsetsCompat.CONSUMED
        }

        // Closing the app ends the StatsPro session, so Back asks once more first.
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                val now = SystemClock.elapsedRealtime()
                if (shownProblem != null || now - lastBackPress < BACK_WINDOW_MS) {
                    finish()
                } else {
                    lastBackPress = now
                    Snackbar.make(root, R.string.back_again, BACK_WINDOW_MS.toInt()).show()
                }
            }
        })

        // Never leave the splash screen up for long, even on a very slow connection.
        main.postDelayed({ splashUp = false }, 3000)

        configureWeb()
        if (savedInstanceState != null && web.restoreState(savedInstanceState) != null) {
            loadStarted = SystemClock.elapsedRealtime()
            showLoading()
        } else {
            load(home.toString())
        }
    }

    @SuppressLint("SetJavaScriptEnabled")
    private fun configureWeb() {
        if (BuildConfig.DEBUG) WebView.setWebContentsDebuggingEnabled(true) // the emulator check drives the page
        web.setBackgroundColor(getColor(R.color.bg))
        with(web.settings) {
            javaScriptEnabled = true
            domStorageEnabled = true
            allowFileAccess = false
            allowContentAccess = false
            mixedContentMode = WebSettings.MIXED_CONTENT_NEVER_ALLOW
            builtInZoomControls = false
            // Links that open a new tab (Buy Pro, Sponsor, Request a quote) go to the phone's browser.
            setSupportMultipleWindows(true)
            javaScriptCanOpenWindowsAutomatically = false
            userAgentString = "$userAgentString StatsProAndroid/${BuildConfig.VERSION_NAME}"
        }
        CookieManager.getInstance().apply {
            setAcceptCookie(true)
            setAcceptThirdPartyCookies(web, true) // Streamlit Cloud signs the page in with its own cookie
        }
        // Fills in newer JavaScript functions that Streamlit uses, for phones with an older
        // Android System WebView (see res/raw/compat.js). Only on the StatsPro address.
        if (WebViewFeature.isFeatureSupported(WebViewFeature.DOCUMENT_START_SCRIPT)) {
            val script = resources.openRawResource(R.raw.compat).bufferedReader().use { it.readText() }
            WebViewCompat.addDocumentStartJavaScript(web, script, setOf("https://$homeHost"))
        }
        web.webViewClient = PageClient()
        web.webChromeClient = ChromeClient()
        web.setDownloadListener { url, userAgent, contentDisposition, mimeType, _ ->
            download(url, userAgent, contentDisposition, mimeType)
        }
    }

    private fun load(url: String) {
        loadStarted = SystemClock.elapsedRealtime()
        showLoading()
        web.loadUrl(url)
    }

    // ------------------------------------------------------------------ pages

    private inner class PageClient : WebViewClient() {
        override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
            val uri = request.url
            val isWeb = uri.scheme == "https" || uri.scheme == "http"
            // Frames inside the page (charts, components) load as they are.
            if (!request.isForMainFrame && isWeb) return false
            if (isWeb && isOurs(uri)) return false
            openOutside(uri)
            return true
        }

        override fun onPageStarted(view: WebView, url: String, favicon: Bitmap?) {
            mainFrameFailed = false
        }

        override fun onPageFinished(view: WebView, url: String) {
            if (!mainFrameFailed) hideProblem()
            splashUp = false
            CookieManager.getInstance().flush()
        }

        override fun onReceivedError(view: WebView, request: WebResourceRequest, error: WebResourceError) {
            if (!request.isForMainFrame) return
            mainFrameFailed = true
            showProblem(if (isOnline()) Problem.ERROR else Problem.OFFLINE)
        }

        override fun onRenderProcessGone(view: WebView, detail: RenderProcessGoneDetail): Boolean {
            // The phone ran out of memory for the page. Start fresh instead of crashing.
            recreate()
            return true
        }
    }

    private inner class ChromeClient : WebChromeClient() {
        override fun onProgressChanged(view: WebView, newProgress: Int) {
            progress.isVisible = newProgress < 100 && !loadingView.isVisible
            progress.setProgressCompat(newProgress, true)
        }

        override fun onShowFileChooser(
            webView: WebView,
            callback: ValueCallback<Array<Uri>>,
            params: FileChooserParams,
        ): Boolean {
            fileCallback?.onReceiveValue(null)
            fileCallback = callback
            // Every file is offered: phones label CSV files in many ways (text/csv,
            // text/comma-separated-values, application/octet-stream), and StatsPro checks the file itself.
            val intent = Intent(Intent.ACTION_GET_CONTENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = "*/*"
                if (params.mode == FileChooserParams.MODE_OPEN_MULTIPLE) putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
            }
            return try {
                pickFiles.launch(intent)
                true
            } catch (e: ActivityNotFoundException) {
                fileCallback = null
                say(getString(R.string.no_file_picker))
                false
            }
        }

        /** A link that opens a new tab: catch its address and give it to the phone's browser. */
        override fun onCreateWindow(view: WebView, isDialog: Boolean, isUserGesture: Boolean, resultMsg: Message): Boolean {
            if (!isUserGesture) return false
            val catcher = WebView(this@MainActivity)
            catcher.webViewClient = object : WebViewClient() {
                override fun shouldOverrideUrlLoading(v: WebView, request: WebResourceRequest): Boolean {
                    openOutside(request.url)
                    v.post { v.destroy() }
                    return true
                }
            }
            (resultMsg.obj as WebView.WebViewTransport).webView = catcher
            resultMsg.sendToTarget()
            return true
        }
    }

    /** The StatsPro address itself, and Streamlit Cloud's sign-in step that public apps pass through. */
    private fun isOurs(uri: Uri): Boolean {
        if (uri.scheme != "https") return false
        val host = uri.host?.lowercase() ?: return false
        return host == homeHost || host == "share.streamlit.io"
    }

    private fun openOutside(uri: Uri) {
        try {
            val intent = if (uri.scheme == "intent") {
                Intent.parseUri(uri.toString(), Intent.URI_INTENT_SCHEME).apply {
                    // Only open apps by their link; never a named component a page picked.
                    component = null
                    selector = null
                    addCategory(Intent.CATEGORY_BROWSABLE)
                }
            } else {
                Intent(Intent.ACTION_VIEW, uri).addCategory(Intent.CATEGORY_BROWSABLE)
            }
            startActivity(intent)
        } catch (e: Exception) {
            say(getString(R.string.no_app_for_link))
        }
    }

    // ------------------------------------------------------------------ loading screen

    /** Keeps "Opening StatsPro…" up until Streamlit has drawn something (or 25 seconds pass). */
    private fun showLoading() {
        loadingView.isVisible = true
        findViewById<View>(R.id.loading_slow).visibility = View.INVISIBLE
        main.removeCallbacks(checkReady)
        main.postDelayed(checkReady, 800)
    }

    private val checkReady: Runnable = object : Runnable {
        override fun run() {
            if (!loadingView.isVisible) return
            val waited = SystemClock.elapsedRealtime() - loadStarted
            if (shownProblem != null || waited > LOADING_MAX_MS) {
                hideLoading()
                if (shownProblem == null) suggestWebViewUpdate()
                return
            }
            if (waited > LOADING_SLOW_MS) findViewById<View>(R.id.loading_slow).visibility = View.VISIBLE
            web.evaluateJavascript(READY_JS) { result ->
                if (result == "true") hideLoading() else main.postDelayed(this, 700)
            }
        }
    }

    /** StatsPro still hasn't appeared: if the phone's web engine is old, offer its Play Store page. */
    private fun suggestWebViewUpdate() {
        if (webViewHinted) return
        val engine = WebViewCompat.getCurrentWebViewPackage(this) ?: return
        val major = engine.versionName?.substringBefore('.')?.toIntOrNull() ?: return
        if (major >= MODERN_WEBVIEW) return
        webViewHinted = true
        Snackbar.make(root, R.string.webview_old, Snackbar.LENGTH_INDEFINITE)
            .setAction(R.string.update) {
                val market = Uri.parse("market://details?id=${engine.packageName}")
                val store = Uri.parse("https://play.google.com/store/apps/details?id=${engine.packageName}")
                try {
                    startActivity(Intent(Intent.ACTION_VIEW, market))
                } catch (e: ActivityNotFoundException) {
                    openOutside(store)
                }
            }
            .show()
    }

    private fun hideLoading() {
        main.removeCallbacks(checkReady)
        splashUp = false
        loadingView.isVisible = false
    }

    // ------------------------------------------------------------------ problems

    private fun showProblem(kind: Problem) {
        shownProblem = kind
        splashUp = false
        progress.isVisible = false
        hideLoading()
        val (title, body) = when (kind) {
            Problem.OFFLINE -> R.string.offline_title to R.string.offline_body
            Problem.ERROR -> R.string.error_title to R.string.error_body
        }
        findViewById<TextView>(R.id.problem_title).setText(title)
        findViewById<TextView>(R.id.problem_body).setText(body)
        findViewById<ImageView>(R.id.problem_icon).isVisible = kind == Problem.OFFLINE
        problemView.isVisible = true
    }

    private fun hideProblem() {
        shownProblem = null
        problemView.isVisible = false
    }

    private fun reload() {
        hideProblem()
        val current = web.url?.let(Uri::parse)?.takeIf { isOurs(it) && it.host?.lowercase() == homeHost }
        load((current ?: home).toString())
    }

    private fun isOnline(): Boolean {
        val cm = getSystemService(ConnectivityManager::class.java) ?: return true
        val caps = cm.getNetworkCapabilities(cm.activeNetwork) ?: return false
        return caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
    }

    override fun onStart() {
        super.onStart()
        // Reload by itself when the phone comes back online.
        val cm = getSystemService(ConnectivityManager::class.java) ?: return
        val callback = object : ConnectivityManager.NetworkCallback() {
            override fun onAvailable(network: Network) {
                runOnUiThread { if (shownProblem == Problem.OFFLINE) reload() }
            }
        }
        try {
            cm.registerDefaultNetworkCallback(callback)
            networkCallback = callback
        } catch (e: Exception) {
            networkCallback = null
        }
    }

    override fun onStop() {
        networkCallback?.let { cb ->
            try {
                getSystemService(ConnectivityManager::class.java)?.unregisterNetworkCallback(cb)
            } catch (e: Exception) {
                // already gone
            }
        }
        networkCallback = null
        super.onStop()
    }

    // ------------------------------------------------------------------ files in

    private fun pickedUris(resultCode: Int, data: Intent?): Array<Uri>? {
        if (resultCode != Activity.RESULT_OK || data == null) return null
        val clip = data.clipData
        if (clip != null && clip.itemCount > 0) return Array(clip.itemCount) { clip.getItemAt(it).uri }
        return data.data?.let { arrayOf(it) }
    }

    // ------------------------------------------------------------------ files out

    /**
     * A download button was pressed. Streamlit's buttons point at a file on the StatsPro server;
     * the app fetches it with the page's cookies and saves it to Downloads.
     */
    private fun download(url: String, userAgent: String, contentDisposition: String?, mimeType: String?) {
        val uri = Uri.parse(url)
        when {
            uri.scheme == "data" -> {
                val name = safeName(URLUtil.guessFileName(url, contentDisposition, mimeType))
                say(getString(R.string.downloading, name))
                io.execute { saveDataUrl(url, name) }
            }
            isOurs(uri) -> {
                val guess = safeName(URLUtil.guessFileName(url, contentDisposition, mimeType))
                say(getString(R.string.downloading, guess))
                io.execute { fetchAndSave(url, userAgent, contentDisposition, mimeType) }
            }
            uri.scheme == "https" -> openOutside(uri)
            else -> say(getString(R.string.download_failed))
        }
    }

    private fun fetchAndSave(url: String, userAgent: String, contentDisposition: String?, mimeType: String?) {
        var saved: Pair<Uri, String>? = null
        var name = safeName(URLUtil.guessFileName(url, contentDisposition, mimeType))
        var mime = mimeType?.takeIf { it.isNotBlank() } ?: "application/octet-stream"
        try {
            val connection = URL(url).openConnection() as HttpURLConnection
            connection.connectTimeout = 30_000
            connection.readTimeout = 120_000
            CookieManager.getInstance().getCookie(url)?.let { connection.setRequestProperty("Cookie", it) }
            connection.setRequestProperty("User-Agent", userAgent)
            try {
                if (connection.responseCode !in 200..299) throw IllegalStateException("HTTP ${connection.responseCode}")
                // The server's own name for the file is the best one.
                val disposition = connection.getHeaderField("Content-Disposition") ?: contentDisposition
                val type = connection.contentType?.substringBefore(';')?.trim()
                if (!type.isNullOrBlank() && type != "application/octet-stream") mime = type
                name = safeName(URLUtil.guessFileName(url, disposition, mime))
                saved = connection.inputStream.use { input -> writeToDownloads(name, mime) { out -> copyLimited(input, out) } }
            } finally {
                connection.disconnect()
            }
        } catch (e: Exception) {
            saved = null
        }
        report(saved, mime)
    }

    private fun saveDataUrl(url: String, name: String) {
        var saved: Pair<Uri, String>? = null
        var mime = "application/octet-stream"
        try {
            val comma = url.indexOf(',')
            if (comma < 0 || comma > 512) throw IllegalArgumentException("not a data address")
            val header = url.substring(5, comma)
            mime = header.substringBefore(';').ifBlank { "text/plain" }
            val payload = url.substring(comma + 1)
            val bytes = if (header.endsWith(";base64")) Base64.decode(payload, Base64.DEFAULT)
            else Uri.decode(payload).toByteArray()
            saved = writeToDownloads(name, mime) { it.write(bytes) }
        } catch (e: Exception) {
            saved = null
        }
        report(saved, mime)
    }

    private fun copyLimited(input: InputStream, out: OutputStream) {
        val buffer = ByteArray(64 * 1024)
        var total = 0L
        while (true) {
            val n = input.read(buffer)
            if (n < 0) break
            total += n
            if (total > MAX_DOWNLOAD_BYTES) throw IllegalStateException("file too large")
            out.write(buffer, 0, n)
        }
    }

    /** Saves to the phone's Downloads (Android 10+) or the app's own Downloads folder (older). */
    private fun writeToDownloads(name: String, mime: String, write: (OutputStream) -> Unit): Pair<Uri, String> {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, name)
                put(MediaStore.Downloads.MIME_TYPE, mime)
                put(MediaStore.Downloads.IS_PENDING, 1)
            }
            val item = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: throw IllegalStateException("Downloads is not available")
            try {
                contentResolver.openOutputStream(item)!!.use(write)
            } catch (e: Exception) {
                contentResolver.delete(item, null, null)
                throw e
            }
            values.clear()
            values.put(MediaStore.Downloads.IS_PENDING, 0)
            contentResolver.update(item, values, null, null)
            // Android may add " (1)" to the name if the file already exists.
            val finalName = contentResolver.query(item, arrayOf(MediaStore.Downloads.DISPLAY_NAME), null, null, null)
                ?.use { c -> if (c.moveToFirst()) c.getString(0) else null } ?: name
            item to finalName
        } else {
            val dir = getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS)
                ?: throw IllegalStateException("storage is not available")
            val file = File(dir, name)
            file.outputStream().use(write)
            FileProvider.getUriForFile(this, "$packageName.files", file) to name
        }
    }

    private fun report(saved: Pair<Uri, String>?, mime: String) {
        runOnUiThread {
            if (saved == null) {
                say(getString(R.string.download_failed))
            } else {
                val text = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) R.string.saved_to_downloads else R.string.saved_file
                say(getString(text, saved.second), getString(R.string.open)) { openFile(saved.first, mime) }
            }
        }
    }

    private fun openFile(uri: Uri, mime: String) {
        val intent = Intent(Intent.ACTION_VIEW)
            .setDataAndType(uri, mime)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        try {
            startActivity(intent)
        } catch (e: ActivityNotFoundException) {
            say(getString(R.string.no_app_to_open))
        }
    }

    private fun safeName(raw: String): String {
        val cleaned = raw.replace(Regex("[\\\\/:*?\"<>|\\p{Cntrl}]"), "_").trim().trim('.')
        return cleaned.take(120).ifBlank { "statspro-download" }
    }

    private fun say(text: String, action: String? = null, onAction: (() -> Unit)? = null) {
        val bar = Snackbar.make(root, text, if (action != null) Snackbar.LENGTH_LONG else Snackbar.LENGTH_SHORT)
        if (action != null && onAction != null) bar.setAction(action) { onAction() }
        bar.show()
    }

    // ------------------------------------------------------------------ lifecycle

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        web.saveState(outState)
    }

    override fun onResume() {
        super.onResume()
        web.onResume()
    }

    override fun onPause() {
        web.onPause()
        CookieManager.getInstance().flush()
        super.onPause()
    }

    override fun onDestroy() {
        main.removeCallbacksAndMessages(null)
        io.shutdown()
        (web.parent as? android.view.ViewGroup)?.removeView(web)
        web.destroy()
        super.onDestroy()
    }

    private companion object {
        const val BACK_WINDOW_MS = 3000L
        const val LOADING_SLOW_MS = 8_000L
        const val LOADING_MAX_MS = 25_000L
        const val MAX_DOWNLOAD_BYTES = 300L * 1024 * 1024

        /** Streamlit's page is made for Chrome 122 or newer; compat.js covers the gaps it hit on older engines. */
        const val MODERN_WEBVIEW = 122

        /**
         * True once Streamlit has drawn its page (in the page itself or in Streamlit Cloud's frame),
         * or Streamlit Cloud shows its "wake the app up" button.
         */
        const val READY_JS = """
            (function () {
              function drawn(d) {
                return !!(d && d.querySelector('[data-testid="stAppViewContainer"], [data-testid="stApp"]'));
              }
              if (drawn(document)) return true;
              var frames = document.querySelectorAll('iframe');
              for (var i = 0; i < frames.length; i++) {
                try { if (drawn(frames[i].contentDocument)) return true; } catch (e) {}
              }
              return Array.prototype.some.call(document.querySelectorAll('button'), function (b) {
                return /back up|wake/i.test(b.innerText);
              });
            })()
        """
    }
}
