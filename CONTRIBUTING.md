# Contributing to easygraph

First off, thanks for taking the time to contribute!

The following is a set of guidelines for contributing to easygraph on GitHub. These are mostly guidelines, not rules. Use your best judgement, and feel free to propose changes to this document in a pull request.

#### Table of contents

[How to contribute](#how-to-contribute)

  * [Reporting bugs](#reporting-bugs)
  * [Suggesting enhancements](#suggesting-enhancements)
  * [Contributing to documentation](#contributing-to-documentation)
  * [Contributing to code](#contributing-to-code)
  * [Issue triage](#issue-triage)
  * [Git workflow](#git-workflow)


## How to contribute

### Reporting bugs

This section guides you through submitting a bug report for easygraph.
Following these guidelines helps maintainers and the community understand your report, reproduce the behavior, and find related reports.

Before opening a report, [check for duplicates](#before-submitting-a-bug-report).
Use the [bug report template](.github/ISSUE_TEMPLATE/---bug-report.md) to describe the problem.

> **Note:** If you find a **Closed** issue that seems like it is the same thing that you're experiencing, open a new issue and include a link to the original issue in the body of your new one.

#### Before submitting a bug report

<!-- * **Check the [FAQs on the official website](https://python-easygraph.org/docs/faq)** for a list of common questions and problems. -->
* **Check that your issue does not already exist in the [issue tracker](https://github.com/easy-graph/Easy-Graph/issues)**.

#### How do I submit a bug report?

Open a report in the [issue tracker](https://github.com/easy-graph/Easy-Graph/issues/new/choose).

Explain the problem and include additional details to help maintainers reproduce the problem:

* **Use a clear and descriptive title** for the issue to identify the problem.
* **Describe the exact steps which reproduce the problem** in as many details as possible.
<!-- * **Provide your pyproject.toml file** in a [Gist](https://gist.github.com) after removing potential private information (like private package repositories). -->
* **Provide specific examples to demonstrate the steps to reproduce the issue**. Include links to files or GitHub projects, or copy-paste-able snippets, which you use in those examples.
* **Describe the behavior you observed after following the steps** and point out what exactly is the problem with that behavior.
* **Explain which behavior you expected to see instead and why.**
<!-- * **If the problem is an unexpected error being raised**, execute the corresponding command in **debug** mode (the `-vvv` option). -->

Provide more context by answering these questions:

* **Did the problem start happening recently** (e.g. after updating to a new version of easygraph) or was this always a problem?
* If the problem started happening recently, **can you reproduce the problem in an older version of easygraph?** What's the most recent version in which the problem doesn't happen?
* **Can you reliably reproduce the issue?** If not, provide details about how often the problem happens and under which conditions it normally happens.

Include details about your configuration and environment:

* **Which version of easygraph are you using?**
* **Which Python version easygraph has been installed for?**
* **What's the name and version of the OS you're using**?

For a GPU issue, include the output of `eg.gpu.info()`. Report the backend
and device IDs from the affected step in `G.run(...).steps` or from
`eg.gpu.last_execution()` just after a successful call inside `eg.gpu.use()`.
If the source is missing, share the warning or error instead. The previous
call's details may still be visible.

### Suggesting enhancements

This section guides you through submitting an enhancement suggestion for easygraph, including completely new features and minor improvements to existing functionality. Following these guidelines helps maintainers and the community understand your suggestion and find related suggestions.

First [check for duplicates](#before-submitting-an-enhancement-suggestion).
Use the [feature request template](.github/ISSUE_TEMPLATE/---feature-request.md)
and [describe how you would use the feature](#how-do-i-submit-an-enhancement-suggestion).

#### Before submitting an enhancement suggestion

<!-- * **Check the [FAQs on the official website](https://python-easygraph.org/docs/faq)** for a list of common questions and problems. -->
* **Check that your issue does not already exist in the [issue tracker](https://github.com/easy-graph/Easy-Graph/issues)**.

#### How do I submit an Enhancement suggestion?

Enhancement suggestions are tracked on the [official issue tracker](https://github.com/easy-graph/Easy-Graph/issues) where you can create a new one and provide the following information:

* **Use a clear and descriptive title** for the issue to identify the suggestion.
* **Provide a step-by-step description of the suggested enhancement** in as many details as possible.
* **Provide specific examples to demonstrate the steps**.
* **Describe the current behavior** and **explain which behavior you expected to see instead** and why.

### Contributing to documentation

One of the simplest ways to get started contributing to a project is through improving documentation. easygraph is constantly evolving, this means that sometimes our documentation has gaps. You can help by
adding missing sections, editing the existing content so it is more accessible or creating new content (tutorials, FAQs, etc).

> **Note:** A great way to understand easygraph's design and how it all fits together, is to add FAQ entries for commonly
> asked questions. easygraph members usually mark issues with [candidate/faq](https://github.com/easy-graph/Easy-Graph/issues?q=is%3Aissue+label%3Acandidate%2Ffaq+) to indicate that the issue either contains a response
> that explains how something works or might benefit from an entry in the FAQ.

Issues pertaining to the documentation are usually marked with the [Documentation](https://github.com/easy-graph/Easy-Graph/labels/Documentation) label.

### Contributing to code

#### Picking an issue

> **Note:** If you are a first time contributor, and are looking for an issue to take on, you might want to look for [Good First Issue](https://github.com/easy-graph/Easy-Graph/issues?q=is%3Aopen+is%3Aissue+label%3A%22Good+First+Issue%22)
> labelled issues. We do our best to label such issues, however we might fall behind at times. So, ask us.

For help navigating the codebase, join our [Discord server](https://discord.gg/ppgcw2wUPg).

#### Local development

On Windows, macOS or Linux, start with a standard CPython 3.8–3.15 environment,
Git, CMake 3.23+ and a C++11 compiler. Clone recursively for the pybind11
submodule. If you [fork the repository](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/fork-a-repo),
substitute your fork's URL.

```bash
git clone --recurse-submodules https://github.com/easy-graph/Easy-Graph.git
cd Easy-Graph
python -m pip install ".[test]"
python -c "import cpp_easygraph as cpp; print(cpp.Graph().number_of_nodes())"
```

For an existing checkout, run `git submodule update --init --recursive`
before installing. See the [examples](examples/README.md) for CPU and
CuPy checks and the [Linux CUDA build](docs/gpu/README.md#native-sessions)
for native snapshots.

easygraph uses the [black](https://github.com/psf/black) coding style and you must ensure that your
code follows it. If not, the CI will fail and your Pull Request will not be merged.

Similarly, the import statements are sorted with [isort](https://github.com/PyCQA/isort)
and special care must be taken to respect it. If you don't, the CI will fail as well.

To make sure that you don't accidentally commit code that does not follow the coding style, you can
install a [pre-commit](https://pre-commit.com/) hook that will check that everything is in order:

```bash
python -m pip install pre-commit
pre-commit install
```

You can also run it anytime using:

```bash
pre-commit run --all-files
```

Your code must always be accompanied by corresponding tests, if tests are not present your code
will not be merged.

#### Run the Tests Locally

Run the test file covering your change from the repository root. For
example, check public function imports and dispatch with
`python -m pytest -q tests/gpu/test_function_families.py`.
Use `python -m pytest -m "not gpu" easygraph` for the [CPU package tests](.github/workflows/test.yaml).

#### Pull requests

* Fill in [the required template](.github/PULL_REQUEST_TEMPLATE.md).
* Be sure that your pull request contains tests that cover the changed or added code.
* If your changes warrant a documentation change, the pull request must also update the documentation.

Keep your branch up to date with the target branch. See [Git workflow](#git-workflow).

### Issue triage

<!-- > **Note:** If you have an issue that hasn't had any attention, you can ping us `@python-easygraph/triage` on the issue. Please, give us reasonable time to get to your issue first, spamming us with messages
> does not help anyone. -->

If you are helping with the triage of reported issues, this section provides some useful information to assist you in your contribution.

#### Triage steps

<!-- 1. If `pyproject.toml` is missing or `-vvv` debug logs (with stack trace) is not provided and required, request that the issue author provides it. -->
1. Attempt to reproduce the issue with the reported easygraph version or request further clarification from the issue author.
1. Ensure the issue is not already resolved. You can attempt to reproduce using the latest preview release and/or easygraph from the main branch.
1. If the issue cannot be reproduced,
   1. clarify with the issue's author,
   <!-- 1. close the issue or notify `@python-easygraph/triage`. -->
1. If the issue can be reproduced,
   1. comment on the issue confirming so
   <!-- 1. notify `@python-easygraph/triage`. -->
   1. if possible, identify the root cause of the issue.
   1. if interested, attempt to fix it via a pull request.

<!-- #### Multiple versions

Often times you would want to attempt to reproduce issues with multiple versions of `easygraph` at the same time. For these use cases, the [pipx project](https://pypa.github.io/pipx/) is useful.

You can set your environment up like so.

```sh
pipx install --suffix @1.0.10 'easygraph==1.0.10'
pipx install --suffix @1.1.0rc1 'easygraph==1.1.0rc1'
pipx install --suffix @master 'easygraph @ git+https://github.com/easy-graph/Easy-Graph'
```

> **Hint:** Do not forget to update your `easygraph@master` installation in sync with upstream.

For `@local` it is recommended that you do something similar to the following as editable installs are not supported for PEP 517 projects.

```sh
# note this will not work for Windows, and we assume you have already run `easygraph install`
cd /path/to/python-easygraph/easygraph
ln -sf $(easygraph run which easygraph) ~/.local/bin/easygraph@local
```

> **Hint:** This mechanism can also be used to test pull requests. -->

### Git Workflow

Target the development branch (`pybind11` in the [PR workflow](.github/workflows/pr_code_check.yaml))
unless a maintainer specifies another branch.

#### Release branch

When a release is ready, the following are required before a release is tagged.

1. A release branch with the prefix `release-`, eg: `release-1.1.0rc1`.
1. A pull request to the development branch for a minor or major release, or to the corresponding bug fix branch for a patch.
   1. Include the release notes in the pull request description.
   1. Update the project version and follow the [Python release checklist](scripts/PYTHON_RELEASE.md) for interpreter changes.
   1. The pull request must have the `Release` label specified.

<!-- Once the branch pull-request is ready and approved, a member of `@python-easygraph/core` will, -->

1. Tag the branch with the version identifier (eg: `1.1.0rc1`).
2. Merge the pull request once the release is created and assets are uploaded by the CI.

> **Note:** In this case, we prefer a merge commit instead of squash or rebase merge.

#### Bug fix branch

Once a minor version (eg: `1.1.0`) is released, a new branch for the minor version (eg: `1.1`) is created for the bug fix releases. Changes identified
or acknowledged by the easygraph team as requiring a bug fix can be submitted as a pull requests against this branch.

At the time of writing only issues meeting the following criteria may be accepted into a bug fix branch. Trivial fixes may be accepted on a
case-by-case basis.

1. The issue breaks a core functionality and/or is a critical regression.
1. The change set does not introduce a new feature or changes an existing functionality.
1. A new minor release is not expected within a reasonable time frame.
1. If the issue affects the next minor/major release, a corresponding fix has been accepted into the main branch.

> **Note:** This is subject to the interpretation of a maintainer within the context of the issue.
