---
version: alpha
name: ML Insights
description: Dark analytical dashboard design system for reproducible classification experiments and validated single-client predictions.
colors:
  primary: "#34d399"
  accent: "#38bdf8"
  warning: "#f59e0b"
  background: "#0b1220"
  background-soft: "#0f1a2c"
  surface: "#131f32"
  border: "#24324a"
  text-primary: "#e5eef7"
  text-secondary: "#cbd5e1"
  text-muted: "#94a3b8"
typography:
  h1:
    fontFamily: IBM Plex Sans
    fontSize: 2rem
    fontWeight: 700
    lineHeight: 1.15
    letterSpacing: -0.02em
  h2:
    fontFamily: IBM Plex Sans
    fontSize: 1.35rem
    fontWeight: 600
    lineHeight: 1.25
    letterSpacing: -0.015em
  h3:
    fontFamily: IBM Plex Sans
    fontSize: 1.05rem
    fontWeight: 600
    lineHeight: 1.3
  body-md:
    fontFamily: IBM Plex Sans
    fontSize: 1rem
    fontWeight: 400
    lineHeight: 1.6
  body-sm:
    fontFamily: IBM Plex Sans
    fontSize: 0.875rem
    fontWeight: 500
    lineHeight: 1.5
rounded:
  sm: 8px
  md: 12px
  full: 999px
spacing:
  xs: 4px
  sm: 8px
  md: 16px
  lg: 24px
---

## Overview

**Surface Mode:** Operate. Opens directly into dataset overview metrics, held-out model comparisons, evaluation curves, and a single-column validated prediction workflow.

## Colors

Deep marine slate (`#0b1220` canvas, `#0f1a2c` sidebar, `#131f32` cards) paired with `#34d399` emerald for primary positive metrics, `#38bdf8` sky-cyan for distributions, and `#f59e0b` amber for feature importance charts.

## Typography

Single sans family across weights with `font-variant-numeric: tabular-nums` on KPIs, confusion matrices, and probability readouts.

## Components & States

- Single-column prediction form with human-readable domain labels, integer formatting where applicable, one-click preset profiles, and baseline-relative result interpretation.
- URL query parameter synchronization (`?section=...`) for deep linking and reload persistence.
