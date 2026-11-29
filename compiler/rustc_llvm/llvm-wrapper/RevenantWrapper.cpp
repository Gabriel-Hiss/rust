// Revenant frontend support: parse a contract .ll with rustc's own LLVM and
// serialize the module into a line format that rustc_revenant consumes.
//
// Format (one record per line, fields separated by '\x1f'):
//   module  <esc lang>
//   global  <esc name> <typesexpr> <const|var> <extern|def> <esc init> <tls|->
//           (an i64 array global prints no init; its nonzero words follow;
//           tls marks a thread-local global, the image's TLS template)
//   word    <esc global> <index> i <u64 value>
//   word    <esc global> <index> p <esc symbol> <byte offset>
//   alias   <esc name> <esc symbol> <byte offset>
//   fn      <esc name> <ret-typesexpr> <va-or-> <extern|def> <vararg> <esc subprogram-name> <subroutine-ditypesexpr>
//   param   <fn-idx> <arg-idx> <typesexpr> <esc name>
//   block   <fn-idx> <block-idx> <esc name>
//   insn    <fn-idx> <block-idx> <esc opcode> <esc result-name-or-> <va-or-> <esc region-or-> <esc text>
//   local   <fn-idx> <esc alloca-name> <typesexpr>
//   dbg     <fn-idx> <esc addr-name> <esc var-name> <ditypesexpr>
//   end
//
// <typesexpr>/<ditypesexpr> are s-expressions with tokens delimited by
// whitespace/parens; esc() also escapes space and parens so tokens are
// unambiguous. va is a hex VA or '-'. region is "kind:i0,i1,...".

#include "LLVMWrapper.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/DebugProgramInstruction.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/AssemblyAnnotationWriter.h"
#include "llvm/IR/ModuleSlotTracker.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/FormattedStream.h"
#include "llvm/Support/SourceMgr.h"

// Every instruction's text, from one print of the whole module.
// `Instruction::print` builds a fresh writer per call, and the writer walks
// all of the module's global objects for their comdats: per instruction,
// that made the dump quadratic (backupD's 650 MB module took 19 min in it).
// The module printer announces each instruction before its indentation and
// comments on it after its metadata; the bytes between are the same text.
namespace {
class InstructionSpans : public llvm::AssemblyAnnotationWriter {
public:
  llvm::DenseMap<const llvm::Instruction *, std::pair<uint64_t, uint64_t>> Spans;

  void emitInstructionAnnot(const llvm::Instruction *I,
                            llvm::formatted_raw_ostream &OS) override {
    Cur = I;
    Start = OS.tell();
  }
  void printInfoComment(const llvm::Value &V,
                        llvm::formatted_raw_ostream &OS) override {
    if (&V == Cur)
      Spans[Cur] = {Start, OS.tell()};
    Cur = nullptr;
  }

private:
  const llvm::Instruction *Cur = nullptr;
  uint64_t Start = 0;
};
} // namespace

static void Esc(llvm::raw_ostream &OS, llvm::StringRef S) {
  for (char C : S) {
    switch (C) {
    case '\\':
      OS << "\\\\";
      break;
    case '\n':
      OS << "\\n";
      break;
    case '\x1f':
      OS << "\\u";
      break;
    case ' ':
      OS << "\\s";
      break;
    case '(':
      OS << "\\l";
      break;
    case ')':
      OS << "\\r";
      break;
    default:
      OS << C;
      break;
    }
  }
}

static void DumpType(llvm::raw_ostream &OS, llvm::Type *T) {
  if (T->isVoidTy()) {
    OS << "(void)";
    return;
  }
  if (T->isIntegerTy()) {
    OS << "(int " << T->getIntegerBitWidth() << ")";
    return;
  }
  if (T->isHalfTy()) {
    OS << "(half)";
    return;
  }
  if (T->isBFloatTy()) {
    OS << "(bfloat)";
    return;
  }
  if (T->isFloatTy()) {
    OS << "(float)";
    return;
  }
  if (T->isDoubleTy()) {
    OS << "(double)";
    return;
  }
  if (T->isX86_FP80Ty()) {
    OS << "(x86fp80)";
    return;
  }
  if (T->isFP128Ty()) {
    OS << "(fp128)";
    return;
  }
  if (T->isPointerTy()) {
    OS << "(ptr " << T->getPointerAddressSpace() << ")";
    return;
  }
  if (auto *AT = llvm::dyn_cast<llvm::ArrayType>(T)) {
    OS << "(array " << AT->getNumElements() << " ";
    DumpType(OS, AT->getElementType());
    OS << ")";
    return;
  }
  if (auto *VT = llvm::dyn_cast<llvm::VectorType>(T)) {
    OS << "(vector " << VT->getElementCount().getKnownMinValue() << " ";
    DumpType(OS, VT->getElementType());
    OS << ")";
    return;
  }
  if (auto *ST = llvm::dyn_cast<llvm::StructType>(T)) {
    OS << "(struct ";
    if (ST->hasName())
      Esc(OS, ST->getName());
    else
      OS << "-";
    for (llvm::Type *Elt : ST->elements()) {
      OS << " ";
      DumpType(OS, Elt);
    }
    OS << ")";
    return;
  }
  if (auto *FT = llvm::dyn_cast<llvm::FunctionType>(T)) {
    OS << "(fn " << (FT->isVarArg() ? "vararg" : "fixed") << " ";
    DumpType(OS, FT->getReturnType());
    for (llvm::Type *P : FT->params()) {
      OS << " ";
      DumpType(OS, P);
    }
    OS << ")";
    return;
  }
  if (T->isLabelTy()) {
    OS << "(label)";
    return;
  }
  // Anything else: fall back to printed form.
  std::string S;
  llvm::raw_string_ostream SS(S);
  T->print(SS);
  OS << "(raw ";
  Esc(OS, SS.str());
  OS << ")";
}

static void DumpDIScopeRef(llvm::raw_ostream &OS, const llvm::Metadata *M);

// DIType s-expr forms:
//   (none)
//   (basic <name> <sizebits> <enc>)
//   (ptr <to>)
//   (typedef <name> <to>)
//   (derived <dwarftag> <name> <to>)     const/volatile/reference/memberptr
//   (array <count-or--> <elt>)
//   (composite <dwarftag> <name> <sizebits> (member <name> <offbits> <ty>)*)
//   (subroutine <ret> <param>*)
static void DumpDIType(llvm::raw_ostream &OS, const llvm::DIType *T) {
  if (!T) {
    OS << "(none)";
    return;
  }
  if (auto *B = llvm::dyn_cast<llvm::DIBasicType>(T)) {
    OS << "(basic ";
    Esc(OS, B->getName());
    OS << " " << B->getSizeInBits() << " " << B->getEncoding() << ")";
    return;
  }
  if (auto *D = llvm::dyn_cast<llvm::DIDerivedType>(T)) {
    if (D->getTag() == llvm::dwarf::DW_TAG_pointer_type) {
      OS << "(ptr ";
      DumpDIScopeRef(OS, D->getBaseType());
      OS << ")";
      return;
    }
    if (D->getTag() == llvm::dwarf::DW_TAG_typedef) {
      OS << "(typedef ";
      Esc(OS, D->getName());
      OS << " ";
      DumpDIScopeRef(OS, D->getBaseType());
      OS << ")";
      return;
    }
    OS << "(derived " << D->getTag() << " ";
    Esc(OS, D->getName());
    OS << " ";
    DumpDIScopeRef(OS, D->getBaseType());
    OS << ")";
    return;
  }
  if (auto *SRT = llvm::dyn_cast<llvm::DISubroutineType>(T)) {
    OS << "(subroutine";
    for (llvm::DIType *Elt : SRT->getTypeArray()) {
      OS << " ";
      DumpDIType(OS, Elt);
    }
    OS << ")";
    return;
  }
  if (auto *C = llvm::dyn_cast<llvm::DICompositeType>(T)) {
    if (C->getTag() == llvm::dwarf::DW_TAG_array_type) {
      int64_t Count = -1;
      if (llvm::DINodeArray Elems = C->getElements())
        for (llvm::DINode *N : Elems)
          if (auto *SR = llvm::dyn_cast<llvm::DISubrange>(N))
            if (auto *CI = SR->getCount().dyn_cast<llvm::ConstantInt *>())
              Count = CI->getSExtValue();
      OS << "(array ";
      if (Count >= 0)
        OS << Count;
      else
        OS << "-";
      OS << " ";
      DumpDIScopeRef(OS, C->getBaseType());
      OS << ")";
      return;
    }
    OS << "(composite " << C->getTag() << " ";
    Esc(OS, C->getName());
    OS << " " << C->getSizeInBits();
    if (llvm::DINodeArray Elems = C->getElements()) {
      for (llvm::DINode *N : Elems) {
        auto *M = llvm::dyn_cast<llvm::DIDerivedType>(N);
        if (!M || M->getTag() != llvm::dwarf::DW_TAG_member)
          continue;
        OS << " (member ";
        Esc(OS, M->getName());
        OS << " " << M->getOffsetInBits() << " ";
        DumpDIScopeRef(OS, M->getBaseType());
        OS << ")";
      }
    }
    OS << ")";
    return;
  }
  OS << "(none)";
}

static void DumpDIScopeRef(llvm::raw_ostream &OS, const llvm::Metadata *M) {
  if (auto *DT = llvm::dyn_cast_or_null<llvm::DIType>(M))
    DumpDIType(OS, DT);
  else
    OS << "(none)";
}

// One slot tracker for the whole dump: printing a value without one numbers
// the entire module again each time. A void instruction has no slot, and
// asking for one makes LLVM build a fresh tracker for the whole module
// (an hour on a 270 MB module), so it has no name either.
static std::string ValueName(const llvm::Value *V, llvm::ModuleSlotTracker &MST) {
  if (!V || V->getType()->isVoidTy())
    return "-";
  if (V->hasName())
    return V->getName().str();
  std::string S;
  llvm::raw_string_ostream SS(S);
  V->printAsOperand(SS, false, MST);
  return SS.str();
}

static std::string MetadataVa(const llvm::MDNode *N) {
  if (!N || N->getNumOperands() == 0)
    return "-";
  auto *CAM = llvm::dyn_cast<llvm::ConstantAsMetadata>(N->getOperand(0));
  auto *CI = CAM ? llvm::dyn_cast<llvm::ConstantInt>(CAM->getValue()) : nullptr;
  if (!CI)
    return "-";
  llvm::SmallString<20> Buf;
  CI->getValue().toStringUnsigned(Buf, 16);
  return "0x" + Buf.str().str();
}

// "-", or "<kind>:<i0>,<i1>,..." from !revenant.region.
static std::string RegionOf(const llvm::Instruction &I) {
  llvm::MDNode *N = I.getMetadata("revenant.region");
  if (!N || N->getNumOperands() == 0)
    return "-";
  auto *MS = llvm::dyn_cast<llvm::MDString>(N->getOperand(0));
  if (!MS)
    return "-";
  std::string Out;
  llvm::raw_string_ostream OS(Out);
  OS << MS->getString() << ":";
  for (unsigned J = 1; J < N->getNumOperands(); J++) {
    if (J > 1)
      OS << ",";
    auto *CAM = llvm::dyn_cast<llvm::ConstantAsMetadata>(N->getOperand(J));
    auto *CI = CAM ? llvm::dyn_cast<llvm::ConstantInt>(CAM->getValue()) : nullptr;
    if (CI)
      OS << CI->getValue();
    else
      OS << "-";
  }
  return OS.str();
}

extern "C" LLVMRustResult LLVMRustRevenantDumpModule(const char *PathPtr,
                                                     RustStringRef Out) {
  llvm::LLVMContext Ctx;
  llvm::SMDiagnostic Err;
  std::unique_ptr<llvm::Module> M = llvm::parseIRFile(PathPtr, Err, Ctx);
  if (!M) {
    std::string Msg;
    llvm::raw_string_ostream SS(Msg);
    Err.print("revenant", SS);
    LLVMRustSetLastError(SS.str().c_str());
    return LLVMRustResult::Failure;
  }

  RawRustStringOstream OS(Out);
  llvm::ModuleSlotTracker MST(M.get());
  InstructionSpans Spans;
  std::string ModuleText;
  {
    llvm::raw_string_ostream MS(ModuleText);
    M->print(MS, &Spans);
  }

  llvm::StringRef Lang;
  if (auto *LangFlag =
          llvm::dyn_cast_or_null<llvm::MDNode>(M->getModuleFlag("revenant.lang")))
    if (auto *S = llvm::dyn_cast<llvm::MDString>(LangFlag->getOperand(0)))
      Lang = S->getString();
  OS << "module\x1f";
  Esc(OS, Lang);
  OS << "\n";

  // The address an initializer word or alias names: a global, alias or
  // function plus a constant byte offset (`ptrtoint (gep i8, @g, k)`).
  const llvm::DataLayout &DL = M->getDataLayout();
  auto SymbolOf = [&DL](const llvm::Constant *C, llvm::StringRef &Name,
                        int64_t &Offset) {
    if (auto *CE = llvm::dyn_cast<llvm::ConstantExpr>(C);
        CE && CE->getOpcode() == llvm::Instruction::PtrToInt)
      C = CE->getOperand(0);
    llvm::APInt Off(64, 0);
    const llvm::Value *Base = C->stripAndAccumulateConstantOffsets(
        DL, Off, /*AllowNonInbounds=*/true);
    auto *G = llvm::dyn_cast<llvm::GlobalValue>(Base);
    if (!G)
      return false;
    Name = G->getName();
    Offset = Off.getSExtValue();
    return true;
  };
  for (const llvm::GlobalVariable &G : M->globals()) {
    OS << "global\x1f";
    Esc(OS, G.getName());
    OS << "\x1f";
    DumpType(OS, G.getValueType());
    OS << "\x1f" << (G.isConstant() ? "const" : "var") << "\x1f"
       << (G.isDeclaration() ? "extern" : "def") << "\x1f";
    // An i64 array (the image blob) is dumped word by word below instead:
    // its printed initializer would be megabytes of `i64 ptrtoint (...)`.
    auto *AT = llvm::dyn_cast<llvm::ArrayType>(G.getValueType());
    const bool Words =
        G.hasInitializer() && AT && AT->getElementType()->isIntegerTy(64);
    if (G.hasInitializer() && !Words) {
      std::string S;
      llvm::raw_string_ostream SS(S);
      G.getInitializer()->print(SS, MST, true);
      Esc(OS, SS.str());
    }
    OS << "\x1f" << (G.isThreadLocal() ? "tls" : "-") << "\n";
    if (!Words)
      continue;
    const llvm::Constant *Init = G.getInitializer();
    for (uint64_t K = 0, N = AT->getNumElements(); K != N; ++K) {
      const llvm::Constant *E = Init->getAggregateElement(K);
      if (!E || E->isNullValue())
        continue;
      OS << "word\x1f";
      Esc(OS, G.getName());
      OS << "\x1f" << K << "\x1f";
      if (auto *CI = llvm::dyn_cast<llvm::ConstantInt>(E)) {
        OS << "i\x1f" << CI->getZExtValue() << "\n";
        continue;
      }
      llvm::StringRef Name;
      int64_t Offset = 0;
      if (SymbolOf(E, Name, Offset)) {
        OS << "p\x1f";
        Esc(OS, Name);
        OS << "\x1f" << Offset << "\n";
      } else {
        OS << "i\x1f" << "0\n";
      }
    }
  }
  for (const llvm::GlobalAlias &A : M->aliases()) {
    llvm::StringRef Name;
    int64_t Offset = 0;
    if (!SymbolOf(A.getAliasee(), Name, Offset))
      continue;
    OS << "alias\x1f";
    Esc(OS, A.getName());
    OS << "\x1f";
    Esc(OS, Name);
    OS << "\x1f" << Offset << "\n";
  }

  unsigned FnIdx = 0;
  for (const llvm::Function &F : *M) {
    OS << "fn\x1f";
    Esc(OS, F.getName());
    OS << "\x1f";
    DumpType(OS, F.getReturnType());
    OS << "\x1f" << MetadataVa(F.getMetadata("revenant.va")) << "\x1f"
       << (F.isDeclaration() ? "extern" : "def") << "\x1f"
       << (F.isVarArg() ? "1" : "0") << "\x1f";
    llvm::DISubprogram *SP = F.getSubprogram();
    if (SP)
      Esc(OS, SP->getName());
    OS << "\x1f";
    if (SP)
      DumpDIScopeRef(OS, SP->getType());
    else
      OS << "(none)";
    OS << "\n";

    unsigned ArgIdx = 0;
    for (const llvm::Argument &A : F.args()) {
      OS << "param\x1f" << FnIdx << "\x1f" << ArgIdx++ << "\x1f";
      DumpType(OS, A.getType());
      OS << "\x1f";
      Esc(OS, A.getName());
      OS << "\n";
    }

    if (!F.isDeclaration()) {
      MST.incorporateFunction(F);
      unsigned BIdx = 0;
      for (const llvm::BasicBlock &BB : F) {
        OS << "block\x1f" << FnIdx << "\x1f" << BIdx << "\x1f";
        Esc(OS, BB.getName());
        OS << "\n";
        for (const llvm::Instruction &I : BB) {
          OS << "insn\x1f" << FnIdx << "\x1f" << BIdx << "\x1f";
          Esc(OS, I.getOpcodeName());
          OS << "\x1f";
          std::string Res = ValueName(&I, MST);
          Esc(OS, Res == "-" ? "" : Res);
          OS << "\x1f" << MetadataVa(I.getMetadata("revenant.va")) << "\x1f";
          Esc(OS, RegionOf(I));
          OS << "\x1f";
          auto Span = Spans.Spans.find(&I);
          if (Span != Spans.Spans.end()) {
            Esc(OS, llvm::StringRef(ModuleText).slice(Span->second.first,
                                                      Span->second.second));
          } else {
            std::string S;
            llvm::raw_string_ostream SS(S);
            I.print(SS, MST);
            Esc(OS, SS.str());
          }
          OS << "\n";
        }
        BIdx++;
      }
      for (const llvm::BasicBlock &BB : F) {
        for (const llvm::Instruction &I : BB) {
          if (auto *AI = llvm::dyn_cast<llvm::AllocaInst>(&I))
            if (AI->hasName()) {
              OS << "local\x1f" << FnIdx << "\x1f";
              Esc(OS, AI->getName());
              OS << "\x1f";
              DumpType(OS, AI->getAllocatedType());
              OS << "\n";
            }

          auto EmitDbg = [&](const llvm::Value *Addr,
                             const llvm::DILocalVariable *Var,
                             const llvm::DIExpression *Expr) {
            if (!Var)
              return;
            if (Expr && Expr->getNumElements() > 0)
              return; // piece expressions: later iteration
            OS << "dbg\x1f" << FnIdx << "\x1f";
            Esc(OS, ValueName(Addr, MST));
            OS << "\x1f";
            Esc(OS, Var->getName());
            OS << "\x1f";
            DumpDIType(OS, Var->getType());
            OS << "\n";
          };

          if (auto *DVI = llvm::dyn_cast<llvm::DbgVariableIntrinsic>(&I))
            EmitDbg(DVI->getVariableLocationOp(0), DVI->getVariable(),
                    DVI->getExpression());
          for (llvm::DbgVariableRecord &DVR :
               llvm::filterDbgVars(I.getDbgRecordRange()))
            if (DVR.getNumVariableLocationOps() > 0)
              EmitDbg(DVR.getVariableLocationOp(0), DVR.getVariable(),
                      DVR.getExpression());
        }
      }
    }
    FnIdx++;
  }

  OS << "end\n";
  return LLVMRustResult::Success;
}
