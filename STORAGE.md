# Lossless checkpoints

In the desktop application open **Checkpoints**. Select a file or folder under **Inputs**, optionally enter an archive name and choose **Collect and compress**. A folder includes all its files, including sidecars, hidden files and subfolders. Group closely related revisions together for the best chance of saving space.

The archive is self-contained. Checkpoints can also be compressed in their existing location with the command line. No staging copy of the originals is needed.

    python NeuronWorkshop/workshop.py checkpoint pack "D:\Training\Run 01" "F:\Saved\Run 01.nwcp"
    python NeuronWorkshop/workshop.py checkpoint verify "F:\Saved\Run 01.nwcp"
    python NeuronWorkshop/workshop.py checkpoint restore "F:\Saved\Run 01.nwcp" "D:\Restored\Run 01"

In the Windows portable edition replace `python NeuronWorkshop/workshop.py` with `.\workshop.cmd`. Use a fresh archive path outside the source and a new restore directory. Close jobs writing to the files before packing.

## Automatic collection

    python NeuronWorkshop/workshop.py checkpoint collect "D:\Training\Run 01"

This creates a timestamped .nwcp beside the file or folder. Pass a destination to choose a different drive. The desktop app uses the workspace Checkpoints folder. Each collection contains a complete snapshot of the selected files and never removes an original. A fresh collection is deliberately independent of older archives. Keep the archives outside the input tree.

For the [historical collector](ADVANCED.md), compression is automatic as well. Restore the archive into a new folder before running legacy tools that need a sources.json manifest and standardized names. The explicit --loose option creates that folder directly.

## What gets verified

Workshop groups data into blocks, stores identical blocks once and tries byte shuffling and lossless compression. For related revisions it can store the differences from another block in the same archive. No tensors are loaded into a model. No numbers are rounded. The packer checks SHA-256 and compares the reconstructed stream against the source files byte for byte before publishing an archive. **Verify archive** rechecks the recorded hashes. **Restore files** writes into a new directory and checks every file before making the directory available.

The archive preserves file contents, names in the collection and empty subdirectories. It does not preserve permissions, timestamps, alternate streams, links or filesystem metadata. Linked entries and unsafe paths are rejected. Only open archives you trust. Checksums detect accidental damage and do not identify the publisher.

## Space planning

A smaller archive only saves space once you move or remove the separate originals. Workshop never removes them. In two test collections of 10 and 17 SafeTensors files, archive sizes were 57.8% and 47.5% of their original sizes. Other files can grow slightly, especially previously compressed or high-entropy data. Leave space for both the archive and a complete test restore. Keep independent backups.

A collection may contain up to 100,000 entries and a 64 MiB index. Split very large runs into smaller groups. Keep the Workshop source or portable release with your backups so you can restore them offline later.
