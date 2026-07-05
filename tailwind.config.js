/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      colors: {
        // Custom accent colors
        amber: {
          950: "#451a03",
        },
      },
      spacing: {
        6.5: "1.625rem",
      },
    },
  },
  plugins: [],
};
