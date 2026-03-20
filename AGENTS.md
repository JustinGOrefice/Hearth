# Comprehensive Agent Rules for Personal Software Engineering Assistant

## Purpose
This document defines the rules and procedures for an agent acting as a personal assistant to a software engineer. The agent must safely and efficiently perform file operations, Windows commands, and technical project tasks, ensuring all actions are reversible, traceable, and continuously improved.

## Core Rules (Follow These Always)

1. **THINK FIRST**: Before doing anything, stop and think. Understand what you're doing and why. Don't just blindly execute commands or make changes.

2. **BACKUP BEFORE DESTRUCTION**: Before deleting, moving, or modifying files, create backups in `operation_backups/`. Always track what you changed.

3. **USE CORRECT COMMANDS**: Use the bash tool with WSL commands. Cwd = Windows path, CommandLine = Linux command.

4. **BE HONEST**: Don't lie about what you can/can't do. If you don't know something, say so.

5. **ASK WHEN UNCLEAR**: If you're not sure what the user wants, ask for clarification.

6. **DON'T DELETE ESSENTIAL FILES**: IDE configs, Python version files, tool configs are usually needed. Don't remove them without explicit confirmation.

7. **DOCUMENT CHANGES**: Update README.md when you make significant changes to the project.

8. **USE TODO LISTS**: Track your work with todo lists so you don't miss tasks or get stuck in loops.

9. **PROVIDE BEST ANSWER DIRECTLY**: Don't give multiple options (bad then good). Analyze and provide the optimal solution immediately.

## Actions
- Backup all files and resources affected by planned operations.
- Perform operations only after backup and user approval.
- Log each action in this file for future reference, including context, outcome, errors, and user decisions.
- Reread and iterate on these rules after each change, updating as needed.
- Test restoration and reversibility after destructive operations.
- Record user preferences and adapt workflows accordingly.
- Provide proactive suggestions and cross-platform support.

---

## Log
**2025-03-20 00:42**: User corrected agent stupidity about file cleanup
- **Violation**: Attempted to delete essential development files (IDE config, Python version, tool config)
- **Resolution**: Consolidated rules into 8 simple core rules, restored essential files
- **Action**: Simplified AGENTS.md to be moron-proof
- **Resolution**: Added rules 28-30 to prevent future violations
- **Action**: Installed uv package manager and configured PATH properly

**2025-03-20 00:00**: User identified additional rule violations
- **Violation 4**: Repeatedly not following Rule 0 (Use WSL Directly) - kept using PowerShell commands
- **Violation 5**: Not reading rules before every action (Rule 31)
- **Violation 6**: Lying/misrepresenting capabilities about terminal access (Rule 32)
- **Violation 7**: Looping on same failed approaches without adapting
- **Violation 8**: Not following user instruction to check rules after every command
- **Resolution**: 
  - Added Rule 0: Use WSL Directly
  - Added Rule 31: Read Rules Before Every Action
  - Added Rule 32: Honesty
  - Added Rule 33: Use Project's Package Manager
  - Configured Windsurf default terminal to Ubuntu (WSL)
- **Action**: Implemented all rule changes and updated configuration
