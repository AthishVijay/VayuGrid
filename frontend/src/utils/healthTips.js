// General, non-medical guidance keyed by AQI category. The six NAQI and six US AQI bands both map to levels 0–5,
// so tips follow the active scale's category. The wording stays general on purpose: no precise health claims.
// The CPCB statements are the official NAQI health statements, shown verbatim for the NAQI scale.

import { activeBands, band, isUs } from './naqi.jsx';

const LEVELS = [
  {
    tone: 'ok',
    headline: 'Air quality is good',
    tips: [
      'A good time for outdoor exercise, walking or cycling.',
      'Airing out your home is a reasonable choice.',
    ],
  },
  {
    tone: 'ok',
    headline: 'Acceptable for most people',
    tips: [
      'Normal outdoor activity is fine for most people.',
      'If you are unusually sensitive to air pollution, notice how you feel and take it easier if needed.',
    ],
  },
  {
    tone: 'warn',
    headline: 'Sensitive groups may want to take care',
    tips: [
      'People with asthma, heart or lung conditions, older adults and children: consider shorter or lighter outdoor exercise.',
      'If you have a prescribed inhaler or medication plan, keep it to hand as usual.',
      'Where you can, walk or exercise on quieter streets rather than beside busy roads.',
    ],
  },
  {
    tone: 'hot',
    headline: 'Consider reducing strenuous outdoor activity',
    tips: [
      'Cut back on long or strenuous outdoor exercise, especially near heavy traffic.',
      'Move workouts indoors or to a time of day when the forecast is lower.',
      'Sensitive groups should limit outdoor exertion.',
    ],
  },
  {
    tone: 'bad',
    headline: 'Limit time and exertion outdoors',
    tips: [
      'Avoid strenuous outdoor activity. Prefer indoor exercise.',
      'Keep windows closed during the worst hours. An air purifier can help indoors.',
      'If you must be outside for a long time, a well-fitting N95/FFP2 mask can reduce exposure.',
    ],
  },
  {
    tone: 'bad',
    headline: 'Stay indoors where possible',
    tips: [
      'Keep outdoor trips short and activity light.',
      'Follow official advisories from CPCB, KSPCB and local health authorities.',
      'Check on vulnerable family members and neighbours.',
    ],
  },
];

// Official CPCB NAQI "possible health impacts" statements (verbatim, by band).
const CPCB_STATEMENTS = [
  'Minimal impact.',
  'Minor breathing discomfort to sensitive people.',
  'Breathing discomfort to people with lung disease such as asthma, and discomfort to people with heart disease, children and older adults.',
  'Breathing discomfort to most people on prolonged exposure.',
  'Respiratory illness on prolonged exposure.',
  'Affects healthy people and seriously impacts those with existing diseases.',
];

export const TIPS_DISCLAIMER = 'General guidance only, not medical advice. If you have symptoms such as persistent coughing, '
  + 'wheezing, chest discomfort or breathlessness, or a health condition, consult a qualified health professional.';

/** Level 0–5 for an AQI value on the active scale, or null. */
export function tipLevel(aqi) {
  const b = band(aqi);
  if (!b) return null;
  return activeBands().indexOf(b);
}

/** { level, band, headline, tone, tips[], official } for an AQI value on the active scale, or null. */
export function tipsFor(aqi) {
  const level = tipLevel(aqi);
  if (level == null || level < 0) return null;
  const L = LEVELS[level];
  return { level, band: band(aqi), headline: L.headline, tone: L.tone, tips: L.tips, official: isUs() ? null : CPCB_STATEMENTS[level] };
}
