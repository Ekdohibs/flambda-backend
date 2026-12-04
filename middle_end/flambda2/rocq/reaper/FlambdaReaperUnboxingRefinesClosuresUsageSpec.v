(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The class of calls of unknown arity of code of [up]
   ([repr_upx_unboxing_nr] of
   FlambdaReaperUnboxingRefinesClosuresUpSpec.v) with the code that may
   come to a callee read off the usages of an analysis, in place of the
   flow of the first rebuilt unit.

   This file is to be reviewed: [usage_code], [usage_reach], [usage_rem],
   [repr_usage_upx_nr], [unknown_calls_live], the statements and the
   examples. The proofs are in
   FlambdaReaperUnboxingRefinesClosuresUsageProofs.v, which needs no
   review.

   The class [repr_flow_upx_nr] reads the flow of the first rebuilt unit
   twice: the code that may come to the callee of a call ([reach],
   [flow_reach2 F1 T1]) and the code that what is left of an
   over-application may call ([rem], [rem_reach F1 T1]). At a node with
   any source, both bring every code. Here both are read off the usages
   of facts [Fu] and tables [Tu], as
   FlambdaReaperUnboxingRefinesClosuresPairedSpec.upx_usage_link reads
   them: [usage_code Fu Tu known n] is the code named by the call
   witness, of known arity if [known] and of unknown arity otherwise, of
   an allocation that has [n] among its usages in [Tu], or that has any
   usage in [Tu]; [usage_reach] is that at the callee, [usage_rem] at the
   first result with a use of a witness of code, of either arity. The
   class [repr_usage_upx_nr] takes them for [reach] and [rem]; [Fu] and
   [Tu] are those of the unit, or those of the first rebuilt unit, which
   the run of the first rebuild is analysed by.

   Where every code of [up] that the usages bring to the callee of a call
   of unknown arity is in the table, [up_unknown_call] allows no call,
   and the class is within [repr_up_unboxing_nr] with the usages in place
   of the flow ([repr_usage_reach_within_up_statement]). With the usages
   of the unit, that holds of every closed table of the unit and closed
   table [cannot_change] where the calls of unknown arity are live
   ([usage_link_reach_in_table_statement], from the usage link, which
   every closed table passes,
   FlambdaReaperUnboxingRefinesClosuresPairedSpec
   .upx_usage_link_of_tables_statement;
   [repr_usage_link_within_up_statement],
   [repr_usage_tables_within_up_statement]): no least solution is asked,
   so the tables of the compiler's schedule are covered.

   The examples ([usage_class_any_source_example_statement]):
   FlambdaReaperUnboxingRefinesClosuresReadSpec.AnySourceCalleeExample,
   whose callee [x16] of unknown arity has any source, with its least
   tables and the rules' [dominated] and [to_unbox], is of the class on
   the usages of the unit and on those of the first rebuilt unit, and of
   [repr_up_unboxing_nr] with the usages: they bring to [x16] the code
   56, whose closure reaches it, and not 54, which unboxes its parameter.
   It is not of [repr_flow_upx_nr] (round cf12): the flow brings 54 to
   [x16], and so does [rem_reach], the first result of the witness of 56
   (its parameter, given a constant) having any source; with the usages
   for [reach] alone, [rem_reach] still keeps it out of the class. The
   unit, its first rebuild and the rebuild in the mode of the fix
   ([rebuild_unit_unbox_repr_fixed], which unboxes the block given to 54
   and keeps the call of [x16]) exit alike.
   FlambdaReaperUnboxingRefinesClosuresUnknownSpec.UnknownClosedExample,
   of [repr_flow_upx_nr] with a closed [T1] that is not least, and whose
   rebuild goes wrong at its call of unknown arity, is of the class on
   neither the usages of the unit nor those of that [T1]
   ([usage_class_closed_example_statement]): they bring to the callee
   only code of the table.

   The statements of FlambdaReaperUnboxingRefinesClosuresUpSpec.v on a
   class read off the usages are in
   FlambdaReaperUnboxingRefinesClosuresUsageUpSpec.v: the usages of the
   first rebuilt unit for the code that may come to a callee, which hold
   on its run (FlambdaReaperUnboxingRefinesClosuresUsageRunSpec.v), and
   the flow for [rem], which FlambdaReaperFlowProofs.step_rem_used gives
   of the flow only; [AnySourceCalleeExample] is not of that class, as
   [rem_reach] brings 54. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresUnknownSpec
  FlambdaReaperUnboxingRefinesClosuresLinkSpec
  FlambdaReaperUnboxingRefinesClosuresReadSpec
  FlambdaReaperUnboxingRefinesClosuresPairedSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperFixFailsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The code that the usages bring                                           *)
(* ======================================================================== *)

(* The code [id] named by the call witness, of known arity if [known] and
   of unknown arity otherwise, of an allocation that has [n] among its
   usages in [T], or has any usage in [T]. *)
Definition usage_code (F : facts) (T : tables) (known : bool) (n : node)
    (id : code_id) : bool :=
  existsb
    (fun '(x, relation, w) =>
       field_eqb relation
         (Field_call_witness
            (if known then Known_arity_code_pointer
             else Unknown_arity_code_pointer))
       && (mem_pair x n (t_usages T) || mem_node x (t_any_usage T))
       && existsb
            (fun '(w', relation', c) =>
               node_eqb w' w
               && field_eqb relation' Field_code_id_of_call_witness
               && node_eqb c (Node_code_id id))
            (f_constructor F))
    (f_constructor F).

(* The code that the usages bring to a call of [f], of known arity if
   [known]. *)
Definition usage_reach (F : facts) (T : tables) (known : bool)
    (f : variable) : code_id -> bool :=
  usage_code F T known (Node_variable f).

(* The code that the usages bring to the first result, with a use, of a
   witness of code: what is left of an over-application may call it. *)
Definition usage_rem (F : facts) (T : tables) (id : code_id) : bool :=
  existsb
    (fun '(w, relation, c) =>
       field_eqb relation Field_code_id_of_call_witness
       && match c with
          | Node_code_id _ => true
          | _ => false
          end
       && existsb
            (fun '(w', relation', r) =>
               node_eqb w' w
               && field_eqb relation' (Field_return_of_call (Normal 0))
               && mem_node r (t_has_usage T)
               && (usage_code F T true r id || usage_code F T false r id))
            (f_constructor F))
    (f_constructor F).

(* The class of [repr_upx_unboxing_nr] with the code that may come to a
   callee, and that what is left of an over-application may call, read
   off the usages of the facts [Fu] and the tables [Tu]. *)
Definition repr_usage_upx_nr (nr up : code_id -> bool)
    (is_local : field -> bool) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (Fu : facts) (Tu : tables) (e : expr) : bool :=
  repr_upx_unboxing_nr nr up is_local F T cannot_change code_deps
    dominated to_unbox tcr (usage_reach Fu Tu) (usage_rem Fu Tu) e.

(* Each call of unknown arity of [e] is live in [T]. *)
Definition unknown_calls_live (T : tables) (e : expr) : Prop :=
  ∀ (ap : apply_expr) (f : variable),
    ap ∈ FlambdaReaperFixFailsSpec.calls_of e ->
    ap_callee ap = Var f ->
    ap_call_kind ap = Indirect_unknown_arity ->
    ap ∈ live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* With the usage link and the calls of unknown arity live, every code of
   [up] that the usages bring to the callee of a call of unknown arity is
   in the table. *)
Definition usage_link_reach_in_table_statement : Prop :=
  ∀ (up : code_id -> bool) (cannot_change : list node) (F : facts)
    (T : tables) (e : expr),
    unknown_calls_live T e ->
    upx_usage_link up cannot_change F T e = true ->
    upx_reach_in_table up cannot_change (usage_reach F T) e = true.

(* Where every code of [up] that the usages bring to the callee of a call
   of unknown arity is in the table, the class on the usages is within
   [repr_up_unboxing_nr] with the usages in place of the flow. *)
Definition repr_usage_reach_within_up_statement : Prop :=
  ∀ (nr up : code_id -> bool) (is_local : field -> bool) (F : facts)
    (T : tables) (cannot_change : list node)
    (code_deps : finite_map code_dep) (dominated : list (node * node))
    (to_unbox tcr : list node) (Fu : facts) (Tu : tables) (e : expr),
    upx_reach_in_table up cannot_change (usage_reach Fu Tu) e = true ->
    repr_usage_upx_nr nr up is_local F T cannot_change code_deps dominated
      to_unbox tcr Fu Tu e
    = true ->
    repr_up_unboxing_nr nr up is_local F T cannot_change code_deps dominated
      to_unbox tcr (usage_reach Fu Tu) (usage_rem Fu Tu) e
    = true.

(* So, with the usages of the unit, the usage link and the calls of
   unknown arity live. *)
Definition repr_usage_link_within_up_statement : Prop :=
  ∀ (nr up : code_id -> bool) (is_local : field -> bool) (F : facts)
    (T : tables) (cannot_change : list node)
    (code_deps : finite_map code_dep) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr),
    unknown_calls_live T e ->
    upx_usage_link up cannot_change F T e = true ->
    repr_usage_upx_nr nr up is_local F T cannot_change code_deps dominated
      to_unbox tcr F T e
    = true ->
    repr_up_unboxing_nr nr up is_local F T cannot_change code_deps dominated
      to_unbox tcr (usage_reach F T) (usage_rem F T) e
    = true.

(* The same for every closed table of the unit and closed table
   [cannot_change]. *)
Definition repr_usage_tables_within_up_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (nr up : code_id -> bool)
    (code_deps : finite_map code_dep) (dominated : list (node * node))
    (to_unbox tcr : list node),
    let F := traverse_unit flag u e in
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local F T = true ->
    check_cc_closed F T cannot_change = true ->
    unknown_calls_live T e ->
    repr_usage_upx_nr nr up is_local F T cannot_change code_deps dominated
      to_unbox tcr F T e
    = true ->
    repr_up_unboxing_nr nr up is_local F T cannot_change code_deps dominated
      to_unbox tcr (usage_reach F T) (usage_rem F T) e
    = true.

(* [AnySourceCalleeExample], with its least tables and the rules'
   [dominated] and [to_unbox], is of the class on the usages and of
   [repr_up_unboxing_nr] with the usages: they bring 56 to the callee
   [x16] and not 54, and what is left of an over-application not 54
   either; so do those of the first rebuilt unit, with its least tables.
   The flow of the first rebuilt unit brings 54 to [x16], and so
   does [rem_reach]; with the usages for [reach] alone, the unit is not of
   the class. The unit, its first rebuild and the rebuild in the mode of
   the fix exit with 33. *)
Definition usage_class_any_source_example_statement : Prop :=
  let e := AnySourceCalleeExample.unit_expr in
  let F := AnySourceCalleeExample.facts in
  let T := AnySourceCalleeExample.tables in
  let cc := AnySourceCalleeExample.cannot_change in
  let F1 := AnySourceCalleeExample.facts1 in
  let T1 := AnySourceCalleeExample.tables1 in
  let up := fun id => Pos.eqb id 54 in
  let nr := fun _ : code_id => false in
  let no_local := FlambdaReaperUnboxing.Examples.no_local in
  let code_deps :=
    unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface e in
  let dom := AnySourceCalleeExample.dominated in
  let tu := AnySourceCalleeExample.to_unbox in
  repr_usage_upx_nr nr up no_local F T cc code_deps dom tu [] F T e = true
  ∧ upx_reach_in_table up cc (usage_reach F T) e = true
  ∧ repr_usage_upx_nr nr up no_local F T cc code_deps dom tu [] F1 T1 e
    = true
  ∧ upx_reach_in_table up cc (usage_reach F1 T1) e = true
  ∧ usage_reach F1 T1 false 16%positive 54%positive = false
  ∧ repr_up_unboxing_nr nr up no_local F T cc code_deps dom tu []
      (usage_reach F T) (usage_rem F T) e
    = true
  ∧ usage_reach F T false 16%positive 54%positive = false
  ∧ usage_reach F T false 16%positive 56%positive = true
  ∧ usage_rem F T 54%positive = false
  ∧ flow_reach2 F1 T1 false 16%positive 54%positive = true
  ∧ rem_reach F1 T1 54%positive = true
  ∧ repr_upx_unboxing_nr nr up no_local F T cc code_deps dom tu []
      (usage_reach F T) (rem_reach F1 T1) e
    = false
  ∧ behaves (State e [] [] empty_static_env empty_heap no_reads)
      (Exits 1%positive [Value_const (Tagged_immediate 33%Z)] empty_heap)
  ∧ behaves
      (State (first_rebuild Auto FlambdaReaperUnboxing.Examples.interface e
                T cc true)
         [] [] empty_static_env empty_heap no_reads)
      (Exits 1%positive [Value_const (Tagged_immediate 33%Z)] empty_heap)
  ∧ behaves
      (State
         (rebuild_unit_unbox_repr_fixed no_local F T cc code_deps dom tu []
            true e)
         [] [] empty_static_env empty_heap no_reads)
      (Exits 1%positive [Value_const (Tagged_immediate 33%Z)] empty_heap).

(* [UnknownClosedExample] of
   FlambdaReaperUnboxingRefinesClosuresUnknownSpec.v, whose rebuild in the
   mode of the fix goes wrong while it is of [repr_flow_upx_nr] with a
   closed [T1] that is not least, is of the class on neither the usages
   of its tables nor those of that [T1]: they bring to the callee [x61]
   of unknown arity the code 55, which is in the table, and not 54, so
   that no code lets [up_unknown_call] take the call, given [x11], which
   [to_unbox] unboxes. *)
Definition usage_class_closed_example_statement : Prop :=
  let F := UnknownClosedExample.facts in
  let T := UnknownClosedExample.tables in
  let e := UnknownClosedExample.unit_expr in
  let cc := UnknownClosedExample.cannot_change in
  let up := fun id => Pos.eqb id 54 in
  let F1 := UnknownClosedExample.facts1 in
  let T1 := UnknownClosedExample.tables1 in
  repr_usage_upx_nr (fun _ => false) up
    FlambdaReaperUnboxing.Examples.no_local F T cc
    UnknownClosedExample.code_deps UnknownClosedExample.dominated
    UnknownClosedExample.to_unbox UnknownClosedExample.tcr F T e
  = false
  ∧ usage_reach F T false 61%positive 54%positive = false
  ∧ usage_reach F T false 61%positive 55%positive = true
  ∧ upx_reach_in_table up cc (usage_reach F T) e = true
  ∧ repr_usage_upx_nr (fun _ => false) up
      FlambdaReaperUnboxing.Examples.no_local F T cc
      UnknownClosedExample.code_deps UnknownClosedExample.dominated
      UnknownClosedExample.to_unbox UnknownClosedExample.tcr F1 T1 e
    = false
  ∧ usage_reach F1 T1 false 61%positive 54%positive = false
  ∧ upx_reach_in_table up cc (usage_reach F1 T1) e = true.

