# Contributing

Questions, bug reports and ideas are welcome.

## Report a problem

Open an [issue](https://github.com/datasciencedynamics/epitext/issues) with what you ran, what you expected, what happened, and your `epitext` and Python versions. **Do not paste patient data or private text.** A made-up example that shows the problem is best.

## Suggest a change

1. Open an issue first for anything larger than a small fix.
2. Fork the repository and set it up as described under Development in the README.
3. Add a test that fails without your change, then run `make test`.
4. Open a pull request that says what changed and why.

`tests/fixtures/` holds labels from a published study. Tests that use it check that results still match the paper, so please do not change those numbers to make a test pass.
