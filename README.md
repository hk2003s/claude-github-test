# Claude GitHub App Test

## Overview

This repository tests the Claude GitHub App integration.

The workflow in `.github/workflows/claude-code.yml` runs `anthropics/claude-code-action` when a comment contains `@claude`, and on pull request open or sync events.

## Setup

Add an `ANTHROPIC_API_KEY` repository secret before using the workflow.
