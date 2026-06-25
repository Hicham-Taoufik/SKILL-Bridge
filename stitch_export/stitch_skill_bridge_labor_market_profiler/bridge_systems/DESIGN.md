---
name: Bridge Systems
colors:
  surface: '#f8f9ff'
  surface-dim: '#cbdbf5'
  surface-bright: '#f8f9ff'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#eff4ff'
  surface-container: '#e5eeff'
  surface-container-high: '#dce9ff'
  surface-container-highest: '#d3e4fe'
  on-surface: '#0b1c30'
  on-surface-variant: '#45464d'
  inverse-surface: '#213145'
  inverse-on-surface: '#eaf1ff'
  outline: '#76777d'
  outline-variant: '#c6c6cd'
  surface-tint: '#565e74'
  primary: '#000000'
  on-primary: '#ffffff'
  primary-container: '#131b2e'
  on-primary-container: '#7c839b'
  inverse-primary: '#bec6e0'
  secondary: '#006591'
  on-secondary: '#ffffff'
  secondary-container: '#39b8fd'
  on-secondary-container: '#004666'
  tertiary: '#000000'
  on-tertiary: '#ffffff'
  tertiary-container: '#00201c'
  on-tertiary-container: '#009485'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#dae2fd'
  primary-fixed-dim: '#bec6e0'
  on-primary-fixed: '#131b2e'
  on-primary-fixed-variant: '#3f465c'
  secondary-fixed: '#c9e6ff'
  secondary-fixed-dim: '#89ceff'
  on-secondary-fixed: '#001e2f'
  on-secondary-fixed-variant: '#004c6e'
  tertiary-fixed: '#71f8e4'
  tertiary-fixed-dim: '#4fdbc8'
  on-tertiary-fixed: '#00201c'
  on-tertiary-fixed-variant: '#005048'
  background: '#f8f9ff'
  on-background: '#0b1c30'
  surface-variant: '#d3e4fe'
typography:
  display-lg:
    fontFamily: Inter
    fontSize: 48px
    fontWeight: '700'
    lineHeight: '1.1'
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Inter
    fontSize: 32px
    fontWeight: '600'
    lineHeight: '1.2'
    letterSpacing: -0.01em
  headline-lg-mobile:
    fontFamily: Inter
    fontSize: 24px
    fontWeight: '600'
    lineHeight: '1.2'
  headline-md:
    fontFamily: Inter
    fontSize: 24px
    fontWeight: '600'
    lineHeight: '1.3'
  headline-sm:
    fontFamily: Inter
    fontSize: 20px
    fontWeight: '600'
    lineHeight: '1.4'
  body-lg:
    fontFamily: Inter
    fontSize: 18px
    fontWeight: '400'
    lineHeight: '1.6'
  body-md:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: '1.5'
  body-sm:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '400'
    lineHeight: '1.5'
  label-md:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '500'
    lineHeight: '1.2'
    letterSpacing: 0.01em
  label-sm:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '600'
    lineHeight: '1.2'
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  unit: 4px
  xs: 4px
  sm: 8px
  md: 16px
  lg: 24px
  xl: 32px
  container-max: 1280px
  gutter: 24px
  margin-mobile: 16px
  margin-desktop: 32px
---

## Brand & Style
The design system is engineered for high-density data environments where clarity and professional trust are paramount. It caters to an enterprise audience navigating complex skill matrices and career pathways. 

The visual style is **Corporate / Modern**, characterized by a rigorous adherence to hierarchy, functional aesthetics, and accessibility. It avoids decorative flourishes in favor of structural integrity. The emotional response is one of reliability, precision, and forward-thinking intelligence—positioning AI not as a gimmick, but as a robust engine for institutional growth.

## Colors
This design system utilizes a palette rooted in institutional stability with progressive accents.

- **Primary (Deep Navy):** Used for global navigation, primary headings, and high-level structural elements to establish authority.
- **Secondary (Professional Blue):** Used for interactive states, primary actions, and progress indicators.
- **Tertiary (Vibrant Teal):** Reserved specifically for "AI-driven" insights, growth trends, and skill acquisition markers to differentiate automated intelligence from manual data.
- **Neutrals:** A range of Cool Greys is used for borders, secondary text, and background layering. 
- **Surface Tints:** Data-heavy views utilize a dedicated light-grey background (`#F8FAFC`) to reduce eye strain and provide contrast against white component cards.

## Typography
The system uses **Inter** for its exceptional legibility in data interfaces and robust support for multi-script environments (English, French, and Arabic).

- **Headlines:** Use Bold and Semi-Bold weights with slight negative letter-spacing for a compact, authoritative feel.
- **Body Text:** Standardizes on a 16px base for accessibility. Line heights are generous (1.5–1.6) to facilitate scanning of long-form career descriptions.
- **Data Labels:** Utilize the Medium (500) weight and a slightly smaller scale to distinguish metadata from content. 
- **Internationalization:** When localized for Arabic, ensure the line-height is increased by 10% to accommodate script height and maintain visual balance.

## Layout & Spacing
This design system employs a **Fixed Grid** model for desktop to ensure data density remains readable on large monitors, transitioning to a fluid layout for mobile.

- **Grid:** A 12-column grid system with 24px gutters. Content is centered with a max-width of 1280px.
- **Rhythm:** An 8px linear scale (with a 4px half-step for micro-adjustments) governs all padding and margins.
- **Mobile Adaption:** At the 768px breakpoint, margins shrink to 16px and the grid collapses to a single-column stack for forms and a two-column layout for small cards.
- **Density:** High-density data lists may use the `sm` (8px) spacing unit for vertical cell padding to maximize information visibility without overcrowding.

## Elevation & Depth
Depth is conveyed through **Tonal Layers** and subtle **Ambient Shadows**. This approach maintains a clean, flat aesthetic while providing necessary visual cues for interactivity.

- **Level 0 (Surface):** The background layer (`#F8FAFC`).
- **Level 1 (Cards/Panels):** Pure white (`#FFFFFF`) with a 1px border in Light Grey (`#E2E8F0`). No shadow.
- **Level 2 (Dropdowns/Modals):** Pure white with a soft, diffused shadow (0px 4px 12px, 5% opacity primary color tint) to indicate temporary overlay.
- **Depth Cues:** High-priority "AI insights" use a very thin 1px Teal outline rather than a shadow to indicate their special status within the system.

## Shapes
The shape language is **Soft (0.25rem)**, reflecting a professional balance between modern approachability and corporate discipline.

- **Standard Elements:** Buttons, input fields, and checkboxes use a 4px (`0.25rem`) corner radius.
- **Large Containers:** Profile cards and modal containers use `rounded-lg` (8px / `0.5rem`).
- **Data Visualization:** Bars in charts and progress indicators use sharp ends or minimal rounding to maintain a precise, technical appearance.

## Components
- **Buttons:** Primary buttons are Solid Navy with white text. Secondary buttons use a Navy outline. AI-specific actions (e.g., "Generate Path") use a Teal-to-Blue gradient.
- **Chips (Skills):** Small, rounded containers with a light grey background and dark grey text. When a skill is "Verified" by AI, the chip gains a Teal left-border.
- **Structured Forms:** Labels are always positioned above the input. Input fields use a 1px border that thickens to 2px Blue on focus. Error states use a soft red border with an icon.
- **Data Lists:** Use alternating row stripes (Zebra striping) only in very high-density views. Standard lists use 1px horizontal dividers.
- **Tabs:** Underlined style for skill categorization (Technical, Soft Skills, Leadership). The active tab uses the Secondary Blue underline.
- **Profile Cards:** Feature a left-aligned avatar, Semi-Bold headline for the name, and a vertical list of "Top Skills" using Chips.
- **Iconography:** Icons must be 24px, 1.5pt stroke weight, using the Primary Navy color. Focus on literal metaphors for data export (tray-down) and career paths (branched nodes).