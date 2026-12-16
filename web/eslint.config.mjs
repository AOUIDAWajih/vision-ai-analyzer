import next from "eslint-config-next";

const config = [
  ...next,
  { ignores: [".next/**", "out/**", "public/**", "playwright-report/**", "test-results/**"] },
];

export default config;
