$ErrorActionPreference = 'Stop'
$source = Join-Path $PSScriptRoot 'README.md'
$target = Join-Path $PSScriptRoot 'dashboard.html'
$md = [IO.File]::ReadAllText($source)
$body = [Text.StringBuilder]::new()

function ConvertTo-LedgerText([string]$Content) {
    $safe = [Net.WebUtility]::HtmlEncode($Content.Trim())
    $safe = $safe -replace '\*\*([^*]+)\*\*', '<strong>$1</strong>'
    return $safe -replace '\[([^\]]+)\]\(((?:https://|[A-Za-z0-9_\u4e00-\u9fff])[^()"<>:]*)\)', '<a href="$2">$1</a>'
}
function Add-LedgerMarkup([string]$Html) {
    [void]$body.AppendLine($Html)
}

$inTable = $false
$number = 0
$headers = @()
foreach ($line in ($md -split '\r?\n')) {
    if ($inTable -and !$line.StartsWith('|')) {
        Add-LedgerMarkup '</tbody></table></div></div>'
        $inTable = $false
    }
    if ($line.StartsWith('# ')) {
        Add-LedgerMarkup ('<header><div>XING4　 /　 MS 3.0　 /　 PTA</div><h1>' + (ConvertTo-LedgerText $line.Substring(2)) + '</h1></header>')
    } elseif ($line.StartsWith('## ')) {
        $number++
        $headers += $line.Substring(3)
        Add-LedgerMarkup ('<h2 id="s' + $number + '">' + (ConvertTo-LedgerText $line.Substring(3)) + '</h2>')
    } elseif ($line.StartsWith('|')) {
        if ($line -match '^\|[-: |]+\|$') { continue }
        $cells = $line.Trim('|').Split('|')
        if (!$inTable) {
            $inTable = $true
            $cols = $cells.Count
            $index = [array]::IndexOf($cells, '进展')
            if ($index -lt 0) { $index = [array]::IndexOf($cells, '状态') }
            Add-LedgerMarkup ('<div class="panel" data-column="' + $index + '"><div class="controls"><input type="search" placeholder="查编号、配置、关键词" aria-label="筛选当前表"><select aria-label="按进展筛选"><option value="">全部状态</option></select><output></output><button type="button">清除筛选</button></div><div class="scroll"><table><thead><tr>')
            foreach ($c in $cells) { Add-LedgerMarkup ('<th>' + (ConvertTo-LedgerText $c) + '</th>') }
            Add-LedgerMarkup '</tr></thead><tbody>'
        } else {
            if ($cols -ne $cells.Count) { throw "表格列数有误 $line" }
            Add-LedgerMarkup '<tr>'
            for ($i=0; $i -lt $cols; $i++) {
                $v = ConvertTo-LedgerText $cells[$i]
                if ($index -eq $i) {
                    $color = if ($v -match '^(通过|已合入)$') { 'done' } elseif ($v -match 'P0|待定位') { 'alert' } else { 'open' }
                    $v = '<span class="'+$color+'">'+$v+'</span>'
                }
                Add-LedgerMarkup ('<td>'+$v+'</td>')
            }
            Add-LedgerMarkup '</tr>'
        }
    } elseif ($line.Trim()) {
        Add-LedgerMarkup ('<p>' + (ConvertTo-LedgerText ($line -replace '^- ', '• ')) + '</p>')
    }
}
if ($inTable) { Add-LedgerMarkup '</tbody></table></div></div>' }
$nav = for ($i=0; $i -lt $headers.Count; $i++) {
    '<a href="#s'+($i+1)+'">'+ (ConvertTo-LedgerText ($headers[$i] -replace '^.+?、','')) +'</a>'
}
$template = @'
<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Xing4 双框架回归看板</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f7fb;color:#172f45;font:15px/1.7 "Microsoft YaHei",sans-serif}main,nav{width:min(1500px,96%);margin:auto}main{padding:26px 0 60px}header{padding:26px 32px;color:#fff;background:linear-gradient(120deg,#103354,#106769);border-radius:14px}header div{letter-spacing:2px;color:#a5f1e0;font-size:12px}h1{font-size:clamp(22px,3vw,34px);margin:4px 0}h2{font-size:21px;margin:34px 0 12px;scroll-margin-top:74px}p{margin:12px 2px}a{color:#0865aa;text-underline-offset:3px}nav{position:sticky;top:0;background:#fff;display:flex;gap:22px;overflow-x:auto;padding:14px;box-shadow:0 1px 4px #132d4312;z-index:3}nav a{white-space:nowrap;text-decoration:none;font-size:14px}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:12px;border-bottom:1px solid #e2eaf0;vertical-align:top;min-width:90px}th{background:#e8eff6;white-space:nowrap;color:#36556c;position:sticky;top:0}td:first-child{font-weight:bold;color:#123e5d;white-space:nowrap}td:nth-last-child(2){min-width:148px}tr:hover{background:#f3fafb}.scroll{overflow:auto;max-height:72vh}.panel{background:white;border:1px solid #dfe7ef;border-radius:12px;overflow:hidden}.controls{display:flex;align-items:center;gap:12px;padding:12px;flex-wrap:wrap}input,button,select{border:1px solid #ccdbe4;border-radius:6px;background:white;padding:8px 11px;font:inherit;font-size:13px;color:#153953}input{width:235px}button{cursor:pointer}output{font-size:13px;color:#4b677a;margin-left:auto}td span{white-space:nowrap;border-radius:4px;font-size:13px;padding:4px 7px}.done{color:#046050;background:#daf5ec}.alert{color:#973912;background:#ffeadb}.open{color:#284e96;background:#e9efff}#s3+.panel table, #s6+.panel table{min-width:1150px}td:has(span){width:1%}td a{white-space:nowrap}@media print{nav,.controls{display:none}body{background:white}.scroll{max-height:none;overflow:visible}tr{break-inside:avoid}td,th{padding:4px;min-width:0!important;white-space:normal!important}table{min-width:0!important;font-size:10px}th{position:static}td span{font-size:10px;white-space:normal}@page{size:A3 landscape;margin:12mm}}
</style></head><body><nav>__NAV__</nav><main>__BODY__</main>
<script>
document.querySelectorAll('.panel').forEach(panel=>{
 const i=Number(panel.dataset.column), rows=[...panel.querySelectorAll('tbody tr')], input=panel.querySelector('input'), select=panel.querySelector('select');
 const status=row=>i<0?'':row.cells[i].textContent.trim();
 if(i<0)select.hidden=true;else for(const v of new Set(rows.map(status)))select.add(new Option(v,v));
 function update(){let count=0;for(const row of rows){row.hidden=!(row.textContent.toLowerCase().includes(input.value.trim().toLowerCase())&&(!select.value||status(row)===select.value));if(!row.hidden)count++}panel.querySelector('output').textContent=count+' / '+rows.length+' 条'}
 input.oninput=select.onchange=update;panel.querySelector('button').onclick=()=>{input.value=select.value='';update()};update();
});
</script></body></html>
'@
$html = $template.Replace('__NAV__',($nav -join '')).Replace('__BODY__',$body.ToString())
[IO.File]::WriteAllText($target,$html,[Text.UTF8Encoding]::new($false))
Write-Output $target
