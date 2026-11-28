Fix `split_csv_line` in starter.py.

Split one CSV line on commas. A comma inside double quotes is part of the field, and the quote characters are not part of the field.
`split_csv_line('a,"b,c",d')` is `["a", "b,c", "d"]`.
`split_csv_line("a,b,c")` is `["a", "b", "c"]`.

Replace starter.py with the full fixed file. Tests stay hidden.
