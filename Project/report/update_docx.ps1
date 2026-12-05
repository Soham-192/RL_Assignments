# Opens Project_Report.docx in Word, updates the table of contents, the lists of
# figures and tables and all page fields, saves it, and exports a PDF copy.
param([string]$Path = "$PSScriptRoot\Project_Report.docx")

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Path)
    $doc.Fields.Update() | Out-Null
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Repaginate()
    foreach ($toc in $doc.TablesOfContents) {
        $toc.Range.ParagraphFormat.SpaceAfter = 0
        $toc.Range.ParagraphFormat.SpaceBefore = 0
        $toc.Range.ParagraphFormat.LineSpacingRule = 0
        $toc.Range.Font.Size = 11
    }
    $doc.Repaginate()
    foreach ($toc in $doc.TablesOfContents) { $toc.UpdatePageNumbers() }
    $doc.Save()
    $pdf = [System.IO.Path]::ChangeExtension($Path, ".pdf")
    $doc.ExportAsFixedFormat($pdf, 17)
    "pages: " + $doc.ComputeStatistics(2)
    $doc.Close()
}
finally {
    $word.Quit()
}
