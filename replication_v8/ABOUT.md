# Revision 8, unchanged

These are the programs, results, analysis plans, tables, figures, paper and supplement of revision 8 (23 December 2026), as they were packed on that day. The input files, the LaTeX sources and the anonymised manuscript are left out. The input files are those listed in [../replication_v9/data](../replication_v9/data/). `SHA256SUMS_v8.txt` lists the checksum of every file of the original package, the input files included.

To run revision 8, link the folder with the input files and start its script from here. Its last step, the comparison with the text, needs the LaTeX sources and is skipped by hand:

    ln -s ../replication_v9/data data
    sh code/run_all.sh quick

**Known error.** The note of Table 4 says that an active month carries 0.1 units of information. The program (`code/cost.py`) drew the size of the correction from a normal law, so that a month carried 0.1 units only on average. Revision 9 corrects this. The other tables are not affected.
