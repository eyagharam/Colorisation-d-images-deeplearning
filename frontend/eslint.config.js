import js from '@eslint/js';
import globals from 'globals';

export default [
  {ignores: ['dist/**', 'node_modules/**']},
  {
    files: ['src/**/*.{js,jsx}'],
    languageOptions: {
      ecmaVersion: 'latest', sourceType: 'module',
      parserOptions: {ecmaFeatures: {jsx: true}}, globals: globals.browser,
    },
    rules: {...js.configs.recommended.rules},
  },
  {
    files: ['tests/**/*.js'],
    languageOptions: {ecmaVersion: 'latest', sourceType: 'module', globals: globals.node},
    rules: {...js.configs.recommended.rules},
  },
];
