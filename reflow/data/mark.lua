-- check document: tag formula n so its glyphs can be found in the PDF
local n = 0
function Math(m)
  n = n + 1
  local style = m.mathtype == 'DisplayMath' and '\\displaystyle ' or ''
  return pandoc.RawInline('latex', '\\mk{'..n..'}{'..style..m.text..'}')
end
function Image() return {} end
