Option Explicit

Dim WshShell, fso, scriptDir, venvPythonW, mainPy, shortPy, shortMain, cmd

Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")

scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
venvPythonW = scriptDir & "\.venv\Scripts\pythonw.exe"
mainPy = scriptDir & "\src\main.py"

If Not fso.FileExists(venvPythonW) Then
    venvPythonW = scriptDir & "\.venv\Scripts\python.exe"
End If

If Not fso.FileExists(venvPythonW) Then
    MsgBox "Please run run.ps1 once to initialize .venv first!", vbExclamation, "Colab Waifu2x Studio"
    WScript.Quit 1
End If

WshShell.CurrentDirectory = scriptDir
shortPy = fso.GetFile(venvPythonW).ShortPath
shortMain = fso.GetFile(mainPy).ShortPath

cmd = Chr(34) & shortPy & Chr(34) & " " & Chr(34) & shortMain & Chr(34)
WshShell.Run cmd, 0, False