# Dev estimate templates for A

The generator rotates through these four development layouts. It writes one final total and one pre-tax subtotal on separate lines. Quotes should preserve the complete labeled lines, including their original spaces and currency symbols.

| Parts label | Final total example | Date example |
|---|---|---|
| `Zone` | `Montant total TTC: 1 850,00 €` | `Date du devis: 2026-11-18` |
| `Pièces` | `Total TTC: 1 850,00 €` | `Date: 18/11/2026` |
| `Parts` | `Amount due: EUR 1850.00` | `Estimate date: November 18, 2026` |
| `Damage location` | `Total incl. VAT: 1,850.00 EUR` | `Date issued: 2026-11-18` |

The first row uses a regular space between thousands groups. The second uses U+00A0. French part labels include `aile avant gauche`, `portière avant gauche`, and `pare-chocs arrière`. English layouts use the corresponding part names with spaces, such as `front left door`.

`make gen` materializes the examples in `evals/splits/dev/files/`. `tests/test_eval_generator.py` checks every in-domain development estimate against the amounts and dates specified by the generator.
