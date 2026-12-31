/* Single-file deployment client. Java 11+ with standard libraries.
 * java WorkshopDelta.java apply   model.bin patch.nwd edit.bin PATCH_SHA256
 * java WorkshopDelta.java reverse edit.bin  patch.nwd back.bin PATCH_SHA256
 * Embedding applications can call WorkshopDelta.apply directly.
 */
import java.io.*;
import java.nio.ByteBuffer;
import java.nio.file.*;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;

public final class WorkshopDelta {
    private static final long MAX = (1L<<53)-1;
    private static final int BLOCK = 1<<20;
    private static final byte[] MAGIC = {'N','W','X','F','E','R',1,0};

    private static MessageDigest sha() {
        try { return MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException e) { throw new IllegalStateException(e); }
    }
    private static void require(boolean ok,String message) throws IOException {
        if (!ok) throw new IOException(message);
    }
    private static String hex(byte[] data) {
        StringBuilder text = new StringBuilder();
        for (byte b:data) text.append(String.format("%02x", b & 255));
        return text.toString();
    }
    private static byte[] diskHash(Path path) throws IOException {
        MessageDigest h=sha();
        try (InputStream is=Files.newInputStream(path)) {
            byte[] buffer=new byte[BLOCK];
            int n;
            while ((n=is.read(buffer))!=-1) h.update(buffer,0,n);
        }
        return h.digest();
    }

    private final MessageDigest contents=sha(), file=sha(), source=sha(), output=sha();
    private long available, pos, first, last;
    private final DataInputStream base, delta;
    private final OutputStream target;
    private final byte[] spool=new byte[BLOCK];
    private WorkshopDelta(DataInputStream src,DataInputStream patch,OutputStream dst,long size) {
        base=src;
        delta=patch;
        target=dst;
        available=size-32;
    }
    private ByteBuffer take(int n) throws IOException {
        require(n<=available,"Truncated patch");
        byte[] data=new byte[n];
        delta.readFully(data);
        contents.update(data);
        file.update(data);
        available-=n;
        return ByteBuffer.wrap(data);
    }
    private void emit(int n,byte[] changes) throws IOException {
        int have=(int)Math.min(n,Math.max(0,first-pos));
        int keep=(int)Math.min(n,Math.max(0,last-pos));
        base.readFully(spool,0,have);
        source.update(spool,0,have);
        byte[] result=spool;
        if (changes!=null) {
            for(int i=0;i<have;i++) changes[i]^=spool[i];
            result=changes;
        } else {
            require(have==n,"Unspecified extension");
        }
        for(int i=keep;i<n;i++) require(result[i]==0,"Invalid padding");
        output.update(result,0,keep);
        target.write(result,0,keep);
        pos+=n;
    }
    private byte[] run(boolean reverse,String pin,long sourceBytes) throws IOException {
        ByteBuffer header=take(128);
        byte[] magic=new byte[8],before=new byte[32],after=new byte[32];
        header.get(magic);
        long a=header.getLong(),b=header.getLong();
        require(Arrays.equals(magic,MAGIC)&&a>=0&&b>=0&&a<=MAX&&b<=MAX&&header.getLong(120)==0,
                "Invalid header");
        first=reverse?b:a;
        last=reverse?a:b;
        header.get(reverse?after:before);
        header.get(reverse?before:after);
        require(first==sourceBytes,"Wrong starting file length");
        while(available>0) {
            ByteBuffer rec=take(12);
            long start=rec.getLong();
            int n=rec.getInt();
            require(start>=pos&&n>0&&n<=BLOCK&&start<=Math.max(a,b)-n,"Out of range patch");
            require(start<=Math.min(a,b)||start==pos,"Missing extension range");
            while(pos<start) emit((int)Math.min(BLOCK,start-pos),null);
            emit(n,take(n).array());
        }
        require(first==last||pos==Math.max(a,b),"Truncated length-changing patch");
        while(pos<first)emit((int)Math.min(BLOCK,first-pos),null);
        byte[] trailer=new byte[32];
        delta.readFully(trailer);
        require(base.read()==-1&&delta.read()==-1,"Input grew while reading");
        require(Arrays.equals(contents.digest(),trailer)&&hex(file.digest(trailer)).equals(pin),
                "Patch digest mismatch");
        require(Arrays.equals(source.digest(),before)&&Arrays.equals(output.digest(),after),
                "Input or output checkpoint mismatch");
        return after;
    }
    /** Return the reconstructed SHA-256. The two inputs remain unchanged. */
    public static String apply(Path src,Path patch,Path out,String pin,boolean reverse) throws IOException {
        require(pin.matches("[0-9a-f]{64}"),"Supply a trusted lowercase patch SHA-256");
        for(Path p:new Path[]{src,patch}) require(Files.isRegularFile(p,LinkOption.NOFOLLOW_LINKS),"Choose regular input files");
        require(!Files.exists(out,LinkOption.NOFOLLOW_LINKS),"Use a new destination");
        Path tmp=Files.createTempFile(out.toAbsolutePath().getParent(),".nw-edit-",".tmp");
        try {
            byte[] result;
            try (DataInputStream a=new DataInputStream(new BufferedInputStream(Files.newInputStream(src)));
                 DataInputStream b=new DataInputStream(new BufferedInputStream(Files.newInputStream(patch)));
                 FileOutputStream stage=new FileOutputStream(tmp.toFile());
                 BufferedOutputStream w=new BufferedOutputStream(stage)) {
                result=new WorkshopDelta(a,b,w,Files.size(patch)).run(reverse,pin,Files.size(src));
                w.flush();
                stage.getFD().sync();
            }
            require(Arrays.equals(result,diskHash(tmp)),"Disk verification failed");
            Files.move(tmp,out);
            return hex(result);
        } finally {
            Files.deleteIfExists(tmp);
        }
    }
    public static void main(String[] args) {
        try {
            require(args.length==5&&(args[0].equals("apply")||args[0].equals("reverse")),
                "Usage: java WorkshopDelta.java apply|reverse SOURCE PATCH OUTPUT PATCH_SHA256");
            System.out.println(apply(Paths.get(args[1]),Paths.get(args[2]),Paths.get(args[3]),args[4],
                             args[0].equals("reverse")));
        } catch (Exception e) {
            System.err.println(e.getMessage());
            System.exit(2);
        }
    }
}
