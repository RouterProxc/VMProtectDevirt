#include "pin.H" 

#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

// Windows x64, Pin 4.x. All addresses are runtime VAs internally.
static KNOB<std::string> Output(
    KNOB_MODE_WRITEONCE, "pintool", "o", "vm", "Output filename prefix");
static KNOB<UINT64> StartRva(
    KNOB_MODE_WRITEONCE, "pintool", "start_rva", "0", "Start at this main-module RVA (0 = all)");
static KNOB<UINT64> EndRva(
    KNOB_MODE_WRITEONCE, "pintool", "end_rva", "0", "Stop before this main-module RVA (0 = no stop)");
static KNOB<UINT32> MinTargets(
    KNOB_MODE_WRITEONCE, "pintool", "min_targets", "2", "Minimum distinct targets for candidates");

using Counts = std::map<ADDRINT, UINT64>;
using Hit = std::pair<ADDRINT, UINT64>;

struct BranchInfo {
    bool isRet = false;
    Counts targets;
};

static PIN_LOCK lock;
static ADDRINT base = 0, high = 0;
static bool ready = false;
static ADDRINT start = 0, end = 0;
static Counts hits;
static std::map<ADDRINT, BranchInfo> branches;
static std::map<THREADID, bool> active;
static std::ofstream hitsFile, dispatcherFile;

static bool InMain(ADDRINT ip) {
    return ready && ip >= base && ip <= high;
}

// Called with lock held. END is excluded; START is included.
// Each thread starts inactive when -start_rva is specified.
static bool ShouldRecord(THREADID tid, ADDRINT ip) {
    if (!start && !end) return true;
    auto it = active.emplace(tid, start == 0).first;
    if (start && ip == start) it->second = true;
    if (end && ip == end) it->second = false;
    return it->second;
}

static VOID CountInstruction(THREADID tid, ADDRINT ip) {
    PIN_GetLock(&lock, tid + 1);
    if (ShouldRecord(tid, ip))
        ++hits[ip];
    PIN_ReleaseLock(&lock);
}

static VOID CountBranch(THREADID tid, ADDRINT ip,
    ADDRINT target, UINT32 isRet) {
    PIN_GetLock(&lock, tid + 1);
    if (ShouldRecord(tid, ip)) {
        ++hits[ip];
        BranchInfo& b = branches[ip];
        b.isRet = isRet != 0;
        ++b.targets[target];
    }
    PIN_ReleaseLock(&lock);
}

static VOID OnImage(IMG img, VOID*) {
    if (!IMG_IsMainExecutable(img)) return;
    base = IMG_LowAddress(img);
    high = IMG_HighAddress(img);

    if (high < base ||
        StartRva.Value() > high - base ||
        EndRva.Value() > high - base) {
        std::cerr << "[!] RVA outside main module\n";
        ready = false;
        return;
    }

    start = StartRva.Value() ? base + StartRva.Value() : 0;
    end = EndRva.Value() ? base + EndRva.Value() : 0;
    ready = true;

    std::cerr << "[+] Module: " << IMG_Name(img)
        << "\n[+] Base: 0x" << std::hex << base
        << "\n[+] Start VA: 0x" << start
        << "\n[+] End VA: 0x" << end
        << std::dec << "\n";
}

static VOID Instrument(INS ins, VOID*) {
    ADDRINT ip = INS_Address(ins);
    if (!InMain(ip)) return;

    // Real targets, calculated by Pin at runtime.
    const bool isRet = INS_IsRet(ins) && !INS_IsIRet(ins);
    const bool isBranch = INS_IsControlFlow(ins) &&
        INS_IsIndirectControlFlow(ins) &&
        (INS_IsBranch(ins) || isRet) &&
        !INS_IsCall(ins) && !INS_IsIRet(ins);

    if (isBranch) {
        INS_InsertCall(ins, IPOINT_BEFORE, (AFUNPTR)CountBranch,
            IARG_THREAD_ID, IARG_INST_PTR,
            IARG_BRANCH_TARGET_ADDR, IARG_UINT32,
            static_cast<UINT32>(isRet), IARG_END);
    }
    else {
        INS_InsertCall(ins, IPOINT_BEFORE, (AFUNPTR)CountInstruction,
            IARG_THREAD_ID, IARG_INST_PTR, IARG_END);
    }
}

static std::vector<Hit> Sorted(const Counts& source) {
    std::vector<Hit> v(source.begin(), source.end());
    std::sort(v.begin(), v.end(), [](const Hit& a, const Hit& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
        });
    return v;
}

static void Address(std::ostream& out, ADDRINT ip) {
    out << "VA=0x" << std::hex << ip;
    if (InMain(ip))
        out << " RVA=0x" << (ip - base);
    else
        out << " RVA=external";
    out << std::dec;
}

struct Candidate {
    ADDRINT ip;
    std::size_t unique;
    UINT64 count;
};

static VOID Fini(INT32 code, VOID*) {
    UINT64 total = 0;
    hitsFile << "MAIN BASE=0x" << std::hex << base << std::dec << "\n\n";
    for (const Hit& h : Sorted(hits)) {
        Address(hitsFile, h.first);
        hitsFile << " | Hits: " << h.second << "\n";
        total += h.second;
    }
    hitsFile << "\nTotal hits: " << total
        << "\nUnique addresses: " << hits.size() << "\n";

    std::vector<Candidate> candidates;
    for (const auto& entry : branches) {
        if (entry.second.targets.size() >= MinTargets.Value()) {
            candidates.push_back({
                entry.first, entry.second.targets.size(), hits.at(entry.first)
                });
        }
    }

    std::sort(candidates.begin(), candidates.end(),
        [](const Candidate& a, const Candidate& b) {
            if (a.unique != b.unique) return a.unique > b.unique;
            if (a.count != b.count) return a.count > b.count;
            return a.ip < b.ip;
        });

    dispatcherFile << "MAIN BASE=0x" << std::hex << base << std::dec
        << "\n=== DISPATCHER CANDIDATES ===\n";
    for (const Candidate& c : candidates) {
        const BranchInfo& b = branches.at(c.ip);
        dispatcherFile << "\n";
        Address(dispatcherFile, c.ip);
        dispatcherFile << "\nType: " << (b.isRet ? "RET" : "INDIRECT JMP")
            << "\nExecutions: " << c.count
            << "\nUnique targets: " << c.unique << "\n";

        for (const Hit& t : Sorted(b.targets)) {
            dispatcherFile << "  -> ";
            Address(dispatcherFile, t.first);
            dispatcherFile << " | Hits: " << t.second << "\n";
        }
    }
    dispatcherFile << "\nCandidates: " << candidates.size()
        << "\nObserved indirect branch sites: " << branches.size() << "\n";

    hitsFile.close();
    dispatcherFile.close();
    std::cerr << "[+] Finished, exit code: " << code
        << "\n[+] Total hits: " << total
        << "\n[+] Candidates: " << candidates.size()
        << "\n[+] Prefix: " << Output.Value() << "\n";
}

int main(int argc, char** argv) {
    if (PIN_Init(argc, argv)) {
        std::cerr << KNOB_BASE::StringKnobSummary() << "\n";
        return 1;
    }
    if (MinTargets.Value() == 0 ||
        (StartRva.Value() && StartRva.Value() == EndRva.Value())) {
        std::cerr << "[!] Invalid options\n";
        return 1;
    }
    hitsFile.open((Output.Value() + "_hits.txt").c_str());
    dispatcherFile.open((Output.Value() + "_dispatcher.txt").c_str());
    if (!hitsFile || !dispatcherFile) {
        std::cerr << "[!] Cannot open output files\n";
        return 1;
    }

    PIN_InitLock(&lock);
    IMG_AddInstrumentFunction(OnImage, nullptr);
    INS_AddInstrumentFunction(Instrument, nullptr);
    PIN_AddFiniFunction(Fini, nullptr);

    PIN_StartProgram();
    return 0;
}
