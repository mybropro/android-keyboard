package org.futo.voiceinput.shared.types

import android.content.Context
import androidx.annotation.StringRes
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.futo.voiceinput.shared.ggml.MoonshineRecognizer
import org.futo.voiceinput.shared.ggml.SpeechRecognizer
import org.futo.voiceinput.shared.ggml.WhisperGGML
import java.io.File
import java.io.FileInputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.security.MessageDigest


// Taken from https://github.com/tensorflow/tflite-support/blob/483c45d002cbed57d219fae1676a4d62b28fba73/tensorflow_lite_support/java/src/java/org/tensorflow/lite/support/common/FileUtil.java#L158
/**
 * Loads a file from the asset folder through memory mapping.
 *
 * @param context Application context to access assets.
 * @param filePath Asset path of the file.
 * @return the loaded memory mapped file.
 * @throws IOException if an I/O error occurs when loading the file model.
 */
@Throws(IOException::class)
private fun loadMappedFile(context: Context, filePath: String): MappedByteBuffer {
    context.assets.openFd(filePath).use { fileDescriptor ->
        FileInputStream(fileDescriptor.fileDescriptor).use { inputStream ->
            val fileChannel = inputStream.channel
            val startOffset = fileDescriptor.startOffset
            val declaredLength = fileDescriptor.declaredLength
            return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
        }
    }
}

// Maybe add `val languages: Set<Language>`
interface ModelLoader {
    @get:StringRes
    val name: Int

    fun exists(context: Context): Boolean
    fun getRequiredDownloadList(context: Context): List<String>

    fun loadRecognizer(context: Context): SpeechRecognizer

    fun key(context: Context): Any

    /**
     * Download any files this model needs but does not yet have, reporting progress in [0, 1].
     * No-op for models that are bundled or imported out-of-band; overridden by downloadable models.
     */
    suspend fun ensureDownloaded(context: Context, onProgress: (Float) -> Unit = {}) {}
}

internal class ModelBuiltInAsset(
    override val name: Int,
    val ggmlFile: String
) : ModelLoader {
    override fun exists(context: Context): Boolean {
        return true
    }

    override fun getRequiredDownloadList(context: Context): List<String> {
        return listOf()
    }

    override fun loadRecognizer(context: Context): SpeechRecognizer {
        val file = loadMappedFile(context, ggmlFile)
        return WhisperGGML(file)
    }

    override fun key(context: Context): Any {
        return "BuiltIn$ggmlFile"
    }
}

/** One downloadable Moonshine model file: [name] on disk, fetched from [url], verified by [sha256]. */
class MoonshineFile(val name: String, val url: String, val sha256: String)

/**
 * A Moonshine model whose files are downloaded on first use into filesDir/[dirName]/ (keeping them
 * out of the APK). Loaded from the filesystem via [MoonshineRecognizer].
 */
internal class ModelMoonshineDownloadable(
    override val name: Int,
    val dirName: String,
    val files: List<MoonshineFile>
) : ModelLoader {
    private fun modelDir(context: Context): File = File(context.filesDir, dirName)

    override fun exists(context: Context): Boolean {
        return getRequiredDownloadList(context).isEmpty()
    }

    override fun getRequiredDownloadList(context: Context): List<String> {
        val dir = modelDir(context)
        return files.filter { !File(dir, it.name).exists() }.map { it.name }
    }

    override fun loadRecognizer(context: Context): SpeechRecognizer {
        return MoonshineRecognizer(modelDir(context).absolutePath, assetManager = null)
    }

    override fun key(context: Context): Any {
        return "MoonshineDownloadable$dirName"
    }

    override suspend fun ensureDownloaded(context: Context, onProgress: (Float) -> Unit) =
        withContext(Dispatchers.IO) {
            val dir = modelDir(context).apply { mkdirs() }
            val pending = files.filter { !File(dir, it.name).exists() }
            pending.forEachIndexed { index, file ->
                downloadAndVerify(file, File(dir, file.name)) { fileFraction ->
                    onProgress((index + fileFraction) / pending.size)
                }
            }
            onProgress(1f)
        }
}

@Throws(IOException::class)
private fun downloadAndVerify(file: MoonshineFile, dest: File, onProgress: (Float) -> Unit) {
    val tmp = File(dest.parentFile, dest.name + ".part")
    val conn = (URL(file.url).openConnection() as HttpURLConnection).apply {
        instanceFollowRedirects = true
        connectTimeout = 30000
        readTimeout = 30000
    }
    try {
        val total = conn.contentLengthLong
        val digest = MessageDigest.getInstance("SHA-256")
        conn.inputStream.use { input ->
            tmp.outputStream().use { output ->
                val buf = ByteArray(64 * 1024)
                var read: Int
                var downloaded = 0L
                while (input.read(buf).also { read = it } >= 0) {
                    output.write(buf, 0, read)
                    digest.update(buf, 0, read)
                    downloaded += read
                    if (total > 0) onProgress(downloaded.toFloat() / total)
                }
            }
        }
        val hex = digest.digest().joinToString("") { "%02x".format(it) }
        if (!hex.equals(file.sha256, ignoreCase = true)) {
            tmp.delete()
            throw IOException("Checksum mismatch for ${file.name}: expected ${file.sha256}, got $hex")
        }
        if (!tmp.renameTo(dest)) {
            tmp.delete()
            throw IOException("Could not move downloaded ${file.name} into place")
        }
    } finally {
        conn.disconnect()
    }
}

@Throws(IOException::class)
private fun tryOpenDownloadedModel(file: File): MappedByteBuffer {
    val fis = file.inputStream()
    val channel = fis.channel

    return channel.map(
        FileChannel.MapMode.READ_ONLY,
        0, channel.size()
    ).load()
}

@Throws(IOException::class)
private fun Context.tryOpenDownloadedModel(pathStr: String): MappedByteBuffer {
    return tryOpenDownloadedModel(File(filesDir, pathStr))
}

internal class ModelDownloadable(
    override val name: Int,
    val ggmlFile: String,
    val checksum: String
) : ModelLoader {
    override fun exists(context: Context): Boolean {
        return getRequiredDownloadList(context).isEmpty()
    }

    override fun getRequiredDownloadList(context: Context): List<String> {
        return listOf(ggmlFile).filter {
            !File(context.filesDir, it).exists()
        }
    }

    override fun loadRecognizer(context: Context): SpeechRecognizer {
        val file = context.tryOpenDownloadedModel(ggmlFile)
        return WhisperGGML(file)
    }

    override fun key(context: Context): Any {
        return "Downloadable$ggmlFile$checksum"
    }
}

public class ModelFileFile(
    override val name: Int,
    val file: File,
) : ModelLoader {
    override fun exists(context: Context): Boolean {
        return file.exists()
    }

    override fun getRequiredDownloadList(context: Context): List<String> {
        return listOf()
    }

    override fun loadRecognizer(context: Context): SpeechRecognizer {
        val file = tryOpenDownloadedModel(file)
        return WhisperGGML(file)
    }

    override fun key(context: Context): Any {
        return "File${file.absolutePath}"
    }
}
