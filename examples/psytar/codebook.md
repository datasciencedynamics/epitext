# Codebook: withdrawal symptoms in antidepressant reviews

Version 1.0. Written from the dataset's documentation only, before anyone on
this project had read a labeled review or seen a result.

Each text is one patient's review of an antidepressant: the side effects they
listed, then their comments.

## `withdrawal`

Code `1` if the reviewer reports symptoms they personally had after stopping,
reducing, missing or switching the drug, or calls their own symptoms withdrawal.

Code `0` otherwise, including:

- side effects while taking the drug as usual
- fear of withdrawal, or warnings about it, with no symptoms of their own
- withdrawal that happened to someone else, or that they only read about
- stopping the drug with no symptoms, or with no mention of any
- the original illness coming back after stopping, unless they call it withdrawal

## Hard cases

- Brief symptoms after a missed dose: `1`.
- Not clear whether symptoms began before or after stopping: `0`.
