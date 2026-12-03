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

(* The premises of FlambdaReaperUnboxingRefinesClosuresReadSpec
   .read_link_of_tables_statement for the compiler's case: the call
   witnesses of the closures of a unit, from the traversal (the premise
   [witnesses_paired] holds of the facts of the unit exactly where each
   closure of the unit is of code that the unit binds); a link read off
   the usages of the allocations that reach a callee, which holds at a
   callee with any source; and the calls in code with a use, which the
   least tables of the unit make live.

   This file is to be reviewed: [closures_resolved], [upx_usage_link],
   [calls_live], the statements and the example. The proofs are in
   FlambdaReaperUnboxingRefinesClosuresPairedProofs.v, which needs no
   review.

   The witnesses. The traversal gives each closure of code [id] its two
   call witnesses when it resolves the closure deps ([add_closure_dep]).
   Where the unit binds [id] (it has a code dep for [id]), they are the
   witnesses that [prepare_code] made for [id]: the one of known arity
   names [id], and the first of unknown arity names [id] too; the witness
   of known arity is a made node, and the traversal gives any source to
   no made node but the call witnesses of the apply deps (made when the
   calls were traversed, after the witnesses of code) and the witnesses
   of the closures of code with no code dep. Where the unit does not bind
   [id] (code of another unit, or deleted code), the traversal makes one
   witness, with any source, for both arities, which names the closure
   itself: the witnesses are then not paired.

   [closures_resolved flag u e]: each closure dep of the traversal of the
   unit names code with a code dep. With it the witnesses are paired
   ([witnesses_paired_resolved_statement]); without it they are not
   ([witnesses_unpaired_unresolved_statement]). The check [read_link]
   follows from the tables of the unit with [closures_resolved] in place
   of [witnesses_paired] ([read_link_of_tables_resolved_statement]), and
   so does the link for the least tables of the first rebuilt unit
   ([read_tables_upx_link_resolved_statement]); so do the six statements
   of FlambdaReaperUnboxingRefinesClosuresReadSpec.v with the tables of
   the unit in place of [read_link]
   ([rebuild_repr_upx_tables_refines_cc_statement] and the others of that
   name, with [calls_live]). The
   premise is needed: on [ExternalClosureExample], a closure of code 99
   that the unit does not bind is called at unknown arity, and every
   premise of [read_link_of_tables_resolved_statement] holds but
   [closures_resolved], with closed tables, while [read_link] fails for
   code 54 ([external_closure_example_statement]). The witness with any
   source brings every code to the callee in the flow, while the call
   enters code 99: a limit of the flow, not of the compiler. (The
   alternation of FlambdaReaperLeast finds no least tables for that unit;
   the tables are closed, the rules applied until nothing is added.)

   The link read off the usages ([upx_usage_link]): at each live call of
   unknown arity of a callee [f], the code of [up] named by the witness of
   unknown arity of an allocation that has [f] among its usages, or that
   has any usage, is in the table. Every closed table passes it
   ([upx_usage_link_of_tables_statement], from
   FlambdaReaperUnboxingRefinesClosuresReadSpec
   .unknown_usage_in_table_statement), at callees with any source too:
   on [AnySourceCalleeExample] it holds for 54, while [upx_link] fails
   there ([usage_link_any_source_example_statement]); it holds on
   [ExternalClosureExample] too. The class of
   FlambdaReaperUnboxingRefinesClosuresUpSpec.v with it in place of the
   flow is not here.

   The calls in code with a use. The first rebuild keeps code whose code
   id has a use in the tables of the unit; [live_calls] asks any usage.
   With the least tables of the unit the two agree
   (FlambdaReaperWrapperShapeSpec.traverse_used_code_ids_statement: a code
   id with a use has any usage), so that the calls in code that the first
   rebuild keeps are live ([live_calls_used_statement],
   [read_link_of_tables_used_statement]). *)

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
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresUnknownSpec
  FlambdaReaperUnboxingRefinesClosuresLinkSpec
  FlambdaReaperUnboxingRefinesClosuresReadSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperFixFailsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The witnesses of the closures                                            *)
(* ======================================================================== *)

(* Each closure dep of the traversal of the unit names code with a code
   dep: each closure of the unit is of code that the unit binds. *)
Definition closures_resolved (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) : bool :=
  forallb
    (fun d =>
       match lookup (cld_closure_code_id d) (unit_code_deps flag u e) with
       | Some _ => true
       | None => false
       end)
    (acc_closure_deps (traverse_unit_acc flag u e)).

(* Where each closure of the unit is of code that the unit binds, the
   witnesses of the facts of the unit are paired. *)
Definition witnesses_paired_resolved_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr),
    closures_resolved flag u e = true ->
    witnesses_paired (traverse_unit flag u e) = true.

(* Where a closure of the unit is of code with no code dep, they are
   not: its one witness has any source. *)
Definition witnesses_unpaired_unresolved_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr),
    closures_resolved flag u e = false ->
    witnesses_paired (traverse_unit flag u e) = false.

(* ======================================================================== *)
(* The check from the tables of the unit                                    *)
(* ======================================================================== *)

(* FlambdaReaperUnboxingRefinesClosuresReadSpec
   .read_link_of_tables_statement with [closures_resolved] in place of
   [witnesses_paired]. *)
Definition read_link_of_tables_resolved_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (up : code_id -> bool) (r : list (node * node)) (F1 : facts),
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    closures_resolved flag u e = true ->
    renaming_ok r e = true ->
    (∀ (ap : apply_expr) (f : variable),
       ap ∈ FlambdaReaperFixFailsSpec.calls_of e ->
       ap_callee ap = Var f ->
       ap_call_kind ap = Indirect_unknown_arity ->
       mem_node (Node_variable f) (nodes_of_facts F1) = true ->
       ap ∈ live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e
       ∧ mem_node (Node_variable f) (t_any_source T) = false) ->
    read_link up cannot_change r (traverse_unit flag u e) T F1 e = true.

(* FlambdaReaperUnboxingRefinesClosuresReadSpec
   .read_tables_upx_link_statement with [closures_resolved] in place of
   [witnesses_paired]: the link for the least tables of the first rebuilt
   unit. *)
Definition read_tables_upx_link_resolved_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (up : code_id -> bool)
    (r : list (node * node)) (F1 : facts),
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    closures_resolved flag u e = true ->
    FlambdaReaperLeastSpec.least_solution is_local F1 T1 ->
    renaming_ok r e = true ->
    analysis_within_read is_local r F1 (traverse_unit flag u e) T = true ->
    (∀ (ap : apply_expr) (f : variable),
       ap ∈ FlambdaReaperFixFailsSpec.calls_of e ->
       ap_callee ap = Var f ->
       ap_call_kind ap = Indirect_unknown_arity ->
       mem_node (Node_variable f) (nodes_of_facts F1) = true ->
       ap ∈ live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e
       ∧ mem_node (Node_variable f) (t_any_source T) = false) ->
    upx_link up cannot_change F1 T1 e = true.

(* ======================================================================== *)
(* The link read off the usages                                             *)
(* ======================================================================== *)

(* At each call of unknown arity of [e], live in the tables [T] of the
   unit, of a callee [f]: every code of [up] named by the witness of
   unknown arity of an allocation that has [f] among its usages in [T],
   or that has any usage in [T], is in the table. Unlike [upx_link], it
   reads the allocations that reach the callee, not its sources: at a
   callee with any source it asks only for the code whose closures reach
   it. *)
Definition upx_usage_link (up : code_id -> bool) (cannot_change : list node)
    (F : facts) (T : tables) (e : expr) : bool :=
  forallb
    (fun ap =>
       match ap_callee ap, ap_call_kind ap with
       | Var f, Indirect_unknown_arity =>
         forallb
           (fun '(x, relation, w) =>
              negb (field_eqb relation
                      (Field_call_witness Unknown_arity_code_pointer)
                    && (mem_pair x (Node_variable f) (t_usages T)
                        || mem_node x (t_any_usage T)))
              || forallb
                   (fun '(w', relation', c) =>
                      negb (node_eqb w' w
                            && field_eqb relation'
                                 Field_code_id_of_call_witness)
                      || match c with
                         | Node_code_id id =>
                           negb (up id)
                           || mem_node (Node_code_id id) cannot_change
                         | _ => true
                         end)
                   (f_constructor F))
           (f_constructor F)
       | _, _ => true
       end)
    (live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e).

(* Every closed table passes the link read off the usages, whatever the
   sources of the callees
   (FlambdaReaperUnboxingRefinesClosuresReadSpec
   .unknown_usage_in_table_statement). *)
Definition upx_usage_link_of_tables_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (up : code_id -> bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    upx_usage_link up cannot_change (traverse_unit flag u e) T e = true.

(* [AnySourceCalleeExample] of
   FlambdaReaperUnboxingRefinesClosuresReadSpec.v, with the least tables:
   its closures are of code that the unit binds, and the link read off
   the usages holds for 54 with the least closed table, while [upx_link]
   fails for 54 at the callee [x16], which has any source (the closure of
   54 reaches no call of unknown arity, that of 56 reaches [x16]). *)
Definition usage_link_any_source_example_statement : Prop :=
  let e := AnySourceCalleeExample.unit_expr in
  let F := AnySourceCalleeExample.facts in
  let T := AnySourceCalleeExample.tables in
  let cc := AnySourceCalleeExample.cannot_change in
  let F1 := AnySourceCalleeExample.facts1 in
  let T1 := AnySourceCalleeExample.tables1 in
  let up := fun id => Pos.eqb id 54 in
  closures_resolved Auto FlambdaReaperUnboxing.Examples.interface e = true
  ∧ upx_usage_link up cc F T e = true
  ∧ upx_link up cc F1 T1 e = false.

(* ======================================================================== *)
(* A closure of code that the unit does not bind                            *)
(* ======================================================================== *)

(* Code 54 reads the field 0 of its parameter [x40] and returns it. The
   unit calls the closure [x60] of 54 directly with the block [x11] of 32
   and 5, then calls at unknown arity with 1 the closure [x63] of code
   99, which the unit does not bind, and exits with the sum of the two
   results. *)
Module ExternalClosureExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition add (a b : simple) : named :=
  Prim (Binary (Int_arith Standard_tagged_immediate Add)) [a; b].

Definition code_54 : code :=
  Code [40] 41 3 4 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 50 Value (load 0 (Var 40)) (return_to 3 [Var 50])).

(* The call of unknown arity. *)
Definition call_63 : apply_expr :=
  {| ap_callee := Var 63; ap_call_kind := Indirect_unknown_arity;
     ap_args := [int 1]; ap_continuation := 30; ap_exn_continuation := 2;
     ap_exn_extra_args := []; ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

(* The direct call. *)
Definition call_60 : apply_expr :=
  {| ap_callee := Var 60; ap_call_kind := Direct 54; ap_args := [Var 11];
     ap_continuation := 20; ap_exn_continuation := 2;
     ap_exn_extra_args := []; ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition unit_expr : expr :=
  Let_static [Bind_code 54 code_54]
    (Let 11 Value (make_block [int 32; int 5])
       (Let 60 Value (Closure_of_set 70 [(70, 54)] [])
          (Let 63 Value (Closure_of_set 73 [(73, 99)] [])
             (Let_cont_non_recursive 20
                (Handler [21] (make_handler_metadata [Value])
                   (Let_cont_non_recursive 30
                      (Handler [31] (make_handler_metadata [Value])
                         (Let 32 Value (add (Var 21) (Var 31))
                            (return_to 1 [Var 32])))
                      (Apply call_63)))
                (Apply call_60))))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

(* Tables closed for the facts: the rules applied with the guards read
   off the tables so far, until nothing is added. *)
Definition tables : tables :=
  FlambdaReaperLeast.inflate no_local facts 200
    FlambdaReaperLeast.empty_tables.

(* The least closed table. *)
Definition cannot_change : list node := derive_cannot_change facts tables.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface
    (first_rebuild Auto interface unit_expr tables cannot_change true).

(* [to_unbox] of the rules. *)
Definition to_unbox : list node :=
  derive_to_unbox no_local facts tables cannot_change max_unbox_size false.

End ExternalClosureExample.

(* On [ExternalClosureExample], with closed tables [T] and the least
   closed table, every premise of [read_link_of_tables_resolved_statement]
   holds but [closures_resolved], and [read_link] fails for 54: the one
   witness of the closure [x63] has any source, so that the flow read off
   the tables brings 54 to [x63], while 54, whose closure reaches no call
   of unknown arity and whose parameter the rules unbox, is out of the
   table. The link read off the usages holds. *)
Definition external_closure_example_statement : Prop :=
  let e := ExternalClosureExample.unit_expr in
  let F := ExternalClosureExample.facts in
  let T := ExternalClosureExample.tables in
  let cc := ExternalClosureExample.cannot_change in
  let F1 := ExternalClosureExample.facts1 in
  let up := fun id => Pos.eqb id 54 in
  in_flow_fragment e = true
  ∧ check_closed Examples.no_local F T = true
  ∧ check_cc_closed F T cc = true
  ∧ renaming_ok [] e = true
  ∧ (∀ (ap : apply_expr) (f : variable),
       ap ∈ FlambdaReaperFixFailsSpec.calls_of e ->
       ap_callee ap = Var f ->
       ap_call_kind ap = Indirect_unknown_arity ->
       mem_node (Node_variable f) (nodes_of_facts F1) = true ->
       ap ∈ live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e
       ∧ mem_node (Node_variable f) (t_any_source T) = false)
  ∧ closures_resolved Auto FlambdaReaperUnboxing.Examples.interface e = false
  ∧ witnesses_paired F = false
  ∧ ExternalClosureExample.to_unbox = [Node_variable 11%positive]
  ∧ mem_node (Node_code_id 54%positive) cc = false
  ∧ read_link up cc [] F T F1 e = false
  ∧ upx_usage_link up cc F T e = true.

(* ======================================================================== *)
(* The calls in code with a use                                             *)
(* ======================================================================== *)

(* With the least tables of the unit, a code id with a use has any usage
   (FlambdaReaperWrapperShapeSpec.traverse_used_code_ids_statement): the
   calls in code whose code id has a use, which the first rebuild keeps,
   are the live calls. *)
Definition live_calls_used_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables),
    is_local_slots_only is_local ->
    FlambdaReaperLeastSpec.least_solution is_local (traverse_unit flag u e)
      T ->
    live_calls (fun c => mem_node (Node_code_id c) (t_has_usage T)) e
    = live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e.

(* [read_link_of_tables_resolved_statement] with the least tables of the
   unit, and the calls asked to be outside code or in code whose code id
   has a use, in place of any usage. *)
Definition read_link_of_tables_used_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (up : code_id -> bool) (r : list (node * node)) (F1 : facts),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    FlambdaReaperLeastSpec.least_solution is_local (traverse_unit flag u e)
      T ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    closures_resolved flag u e = true ->
    renaming_ok r e = true ->
    (∀ (ap : apply_expr) (f : variable),
       ap ∈ FlambdaReaperFixFailsSpec.calls_of e ->
       ap_callee ap = Var f ->
       ap_call_kind ap = Indirect_unknown_arity ->
       mem_node (Node_variable f) (nodes_of_facts F1) = true ->
       ap ∈ live_calls (fun c => mem_node (Node_code_id c) (t_has_usage T)) e
       ∧ mem_node (Node_variable f) (t_any_source T) = false) ->
    read_link up cannot_change r (traverse_unit flag u e) T F1 e = true.

(* ======================================================================== *)
(* The statements from the tables of the unit                               *)
(* ======================================================================== *)

(* Each call of unknown arity of [e] whose callee [f] is a node of [F1] is
   live in [T], with no any source of [f] in [T]: the premise on the calls
   of [read_link_of_tables_resolved_statement]. *)
Definition calls_live (T : tables) (F1 : facts) (e : expr) : Prop :=
  ∀ (ap : apply_expr) (f : variable),
    ap ∈ FlambdaReaperFixFailsSpec.calls_of e ->
    ap_callee ap = Var f ->
    ap_call_kind ap = Indirect_unknown_arity ->
    mem_node (Node_variable f) (nodes_of_facts F1) = true ->
    ap ∈ live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e
    ∧ mem_node (Node_variable f) (t_any_source T) = false.

(* The statements of FlambdaReaperUnboxingRefinesClosuresReadSpec.v with
   the tables of the unit in place of [read_link]: the table
   [cannot_change] closed, each closure of the unit of code that the unit
   binds, and each call of unknown arity whose callee is a node of the
   first rebuilt unit live, with a callee of no any source
   ([read_link_of_tables_resolved_statement]). *)
Definition rebuild_repr_upx_tables_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperLeastSpec.least_solution is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    closures_resolved flag u e = true ->
    calls_live T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_tables_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperLeastSpec.least_solution is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    closures_resolved flag u e = true ->
    calls_live T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_tables_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperLeastSpec.least_solution is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    closures_resolved flag u e = true ->
    calls_live T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_tables_with_types_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperLeastSpec.least_solution is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    closures_resolved flag u e = true ->
    calls_live T
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

Definition rebuild_repr_upx_tables_with_types_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (r : list (node * node)),
    FlambdaReaperLeastSpec.least_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperLeastSpec.least_solution is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    closures_resolved flag u e = true ->
    calls_live T
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

Definition rebuild_repr_upx_tables_with_types_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (r : list (node * node)),
    FlambdaReaperLeastSpec.least_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperLeastSpec.least_solution is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    closures_resolved flag u e = true ->
    calls_live T
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).
