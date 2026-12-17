// API page: the shared site header and quick-start cards, then Swagger UI for /openapi.json in the site's dark theme.
"use strict";

for (const el of document.querySelectorAll(".origin")) el.textContent = location.origin;

SwaggerUIBundle({
  url: "/openapi.json",
  dom_id: "#swagger",
  presets: [SwaggerUIBundle.presets.apis],
  layout: "BaseLayout",
  deepLinking: false, // a history entry per opened endpoint would stop Back from leaving the page
  docExpansion: "list",
  defaultModelsExpandDepth: -1, // hide the schema list at the bottom; each endpoint still shows its own
  displayRequestDuration: true,
  syntaxHighlight: { theme: "monokai" },
});
