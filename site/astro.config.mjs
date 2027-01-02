import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: 'https://videepo.com',
  integrations: [
    starlight({
      title: 'Videepo Studio',
      description:
        'Local-first AI Video-to-Video & Episodic VFX Directorial Harness for ComfyUI — Multi-Track Alpha NLE, Character Bibles, and VLM Automation.',
      favicon: '/favicon.svg',
      social: {
        github: 'https://github.com/Videepo/Videepo-Studio',
      },
      customCss: ['./src/styles/custom.css'],
      sidebar: [
        {
          label: 'Getting Started',
          items: [
            { label: 'Overview & Architecture', slug: 'docs' },
            { label: 'Quickstart & Installation', slug: 'docs/getting-started/quickstart' },
            { label: 'Hardware & VRAM Tiers', slug: 'docs/getting-started/hardware-tiers' },
          ],
        },
        {
          label: 'Directorial Workflows',
          items: [
            { label: 'NLE Editor & 6 Swimlanes', slug: 'docs/workflows/nle-and-swimlanes' },
            { label: 'Character Bible & Transformations', slug: 'docs/workflows/character-bible' },
            { label: 'VLM Director, Dojo & Campaigns', slug: 'docs/workflows/director-and-dojo' },
          ],
        },
        {
          label: 'Operations & Licensing',
          items: [
            { label: 'Security & Split GPU Worker', slug: 'docs/operations/security-and-cluster' },
            { label: 'AGPL-3.0 & Commercial License', slug: 'docs/licensing' },
          ],
        },
      ],
    }),
  ],
});
