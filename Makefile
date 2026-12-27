pre-commit:
	pre-commit run --all-files

test:
	tox

publish:
	@echo "Follow scripts/PYTHON_RELEASE.md to verify and dispatch wheel_publish.yml."

bump:
	bump2version patch

.PHONY: pre-commit test publish bump
