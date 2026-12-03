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

(* The link of FlambdaReaperUnboxingRefinesClosuresUnknownSpec.v
   ([upx_link]) for the least tables of the first rebuilt unit, through
   the check [analysis_within_read] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v: the flow of the least
   tables [T1] of the first rebuilt unit, at a callee that the renaming
   keeps, is within the flow that the facts [F] and the tables [T] of the
   unit give there with poison, so that the link follows from a check on
   the unit ([read_link]), which the tables [T] give at the live calls.

   This file is to be reviewed: [read_link], [witnesses_paired], the
   statements and the examples. The proofs are in
   FlambdaReaperUnboxingRefinesClosuresReadProofs.v, which needs no
   review.

   The least tables of the first rebuilt unit and the closed ones. The
   rules have guards (no any usage of the base of a read, no any source
   of the node an alias reads), so the least tables [T1] are not below a
   closed table [T'] tuple by tuple: where [T'] gives the base any usage,
   it may lack an alias that [T1] has. They are below it up to any usage
   and any source: every tuple that the rules derive, whatever the guards
   they are read off, has in [T'] a counterpart (an alias as a flow of the
   uses and the sources between its two nodes, a usage or a source up to
   any usage or any source; FlambdaReaperUnboxingRefinesClosuresReadProofs
   .derivable_covered). So the flow of [T1] at a callee is within that of
   [T'] ([least_flow_below_statement]): a source of the callee in [T1] is
   one in [T'] or the callee has any source there. The least tables give
   no source and no any source to a node of no fact
   ([least_absent_flow_statement]).

   The renaming and the poison. Where [analysis_within_read is_local r F1
   F T] holds, the tables pulled by [r] from [read_tables] are closed for
   the facts [F1] of the first rebuilt unit
   (FlambdaReaperUnboxingRefinesWithin9Spec.read_closed_statement); their
   sources and any sources at the nodes of the unit are those of
   [poisoned_tables F T] (any source added at the nodes with no use). The
   constructors of the call witnesses of [F1], renamed, are those of [F]
   (poison goes only to real fields), its inputs [any_source] are among
   those of [F], and [renaming_ok] leaves the code ids. So the flow of the
   least [T1] at a callee [f] that [r] keeps is within the flow read off
   [F] and [poisoned_tables F T] at [f] ([read_flow_within_statement]).

   The check. [read_link up cannot_change r F T F1 e]: at every call of
   unknown arity of [e] of a callee [f], either [f] is a node of no fact
   of [F1] (the first rebuild deleted the code that holds the call, and
   [f] with it) or [r] keeps [f] and every code of [up] that the flow read
   off [F] and [poisoned_tables F T] brings to [f] is in the table.
   With the check and the least [T1], the link holds
   ([read_link_upx_link_statement]), and the statements of
   FlambdaReaperUnboxingRefinesClosuresUnknownSpec.v with the link hold
   with the least [T1], [analysis_within_read], [renaming_ok] and
   [read_link] in its place ([rebuild_repr_upx_read_refines_cc_statement]
   and the others of that name).

   What the tables [T] give of the check ([read_link_of_tables_statement]):
   with [cannot_change] closed, it holds where each call of unknown arity
   whose callee [f] is a node of [F1] is live (outside code, or in code
   whose code id has any usage in [T]) and [f] has no any source in [T],
   [r] is [renaming_ok] (it keeps [f], a variable of [e]), and the call
   witnesses of known arity of [F] have no
   any source and come with one of unknown arity of the same allocation
   that names the same code ([witnesses_paired]): the live call gives [f]
   a use (so no poison at [f]), a source of [f] then brings to [f] only
   code named by a witness of unknown arity, which
   FlambdaReaperUnboxingRefinesClosuresLinkSpec
   .unknown_source_in_table_statement puts in the table. With
   [read_link_upx_link_statement], the link follows
   ([read_tables_upx_link_statement]).

   The examples. The counterexample of round cf10
   ([UnknownClosedExample]) passes [analysis_within_read] with no
   renaming, [witnesses_paired] and [read_link], and so the link with the
   least tables of its first rebuilt unit ([read_link_example_statement]).
   [LinkDeadCallExample] of FlambdaReaperUnboxingRefinesClosuresLinkSpec.v,
   whose call of unknown arity is in code that no call enters, passes
   [analysis_within_read] with no renaming and [read_link]: its callee
   [x65], which has no use in [T] (so any source in the tables with
   poison), is a node of no fact of the first rebuilt unit
   ([read_link_dead_call_example_statement]).

   Where the route fails: a callee with any source in [T1]. There the
   flow of [T1] brings every code to the callee, while the rules give a
   use to the witness of unknown arity of an allocation that reaches the
   callee through its usages, or has any usage, and not to that of every
   code ([unknown_usage_in_table_statement]: [alias_constructor_usage]
   aliases the reader of the witness off the callee to the witness of the
   allocation): the link fails for every code of [up] out of the table,
   also with the least tables ([read_any_source_callee_example_statement],
   [AnySourceCalleeExample]: the closure of 56 given to [Opaque_identity],
   whose result [x16] is called at unknown arity, and code 54, which
   unboxes its parameter and whose closure is only called directly; the
   unit passes [analysis_within_read] with no renaming, and the link and
   [read_link] fail for 54). Such a unit is not of the class: its call of
   unknown arity is of neither [repr_call_o] nor [up_unknown_call]. A unit
   of the class that binds code of [up] has a callee of unknown arity with
   any source in [T1] only at a call of [up_unknown_call] ([repr_call_o]
   asks that the flow bring no code of [up]), whose arguments the code of
   [up] it names accepts
   ([up_arg_ok]: an unboxed name at a parameter that the code unboxes);
   the tables of the unit say that such an argument escapes
   (FlambdaReaperUnboxingRefinesClosuresLinkSpec
   .unknown_any_source_escapes_statement), but the class takes [to_unbox]
   as given, and a parameter that the code deletes accepts any argument.
   Also not covered by [read_link_of_tables_statement]: a call in code
   whose code id has a use but no any usage in [T] (kept by the first
   rebuild, its facts not propagated) whose callee the first rebuilt unit
   keeps, and units whose witnesses are not paired (a closure of code of
   no unit has a witness of known arity with any source). *)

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
  FlambdaReaperUnboxingRefinesClosuresLinkSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperTypes
  FlambdaReaperTypesSpec
  FlambdaStaticsInScopeSpec FlambdaReaperFixFailsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The least tables and the closed ones                                     *)
(* ======================================================================== *)

(* The flow of the least tables [T1] of facts [F1] is within that of every
   table [T'] closed for them. *)
Definition least_flow_below_statement : Prop :=
  ∀ (is_local : field -> bool) (F1 : facts) (T1 T' : tables) (known : bool)
    (f : variable) (id : code_id),
    FlambdaReaperLeastSpec.least_solution is_local F1 T1 ->
    closed is_local (graph_of_facts F1) (solution_of_tables T') ->
    flow_reach2 F1 T1 known f id = true ->
    flow_reach2 F1 T' known f id = true.

(* The least tables bring no code to a variable of no fact. *)
Definition least_absent_flow_statement : Prop :=
  ∀ (is_local : field -> bool) (F1 : facts) (T1 : tables) (known : bool)
    (f : variable) (id : code_id),
    FlambdaReaperLeastSpec.least_solution is_local F1 T1 ->
    mem_node (Node_variable f) (nodes_of_facts F1) = false ->
    flow_reach2 F1 T1 known f id = false.

(* ======================================================================== *)
(* The flow of the first rebuilt unit through the check                     *)
(* ======================================================================== *)

(* Where [analysis_within_read] holds, the flow of the least tables [T1]
   of the facts [F1] of the first rebuilt unit, at a variable [f] that the
   renaming keeps, is within the flow read off the facts [F] of the unit
   and its tables [T] with poison. *)
Definition read_flow_within_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T T1 : tables) (e : expr) (known : bool) (f : variable)
    (id : code_id),
    FlambdaReaperLeastSpec.least_solution is_local F1 T1 ->
    analysis_within_read is_local r F1 F T = true ->
    check_closed is_local F T = true ->
    check_local_reads_used is_local F T = true ->
    renaming_ok r e = true ->
    renamed r (Node_variable f) = Node_variable f ->
    flow_reach2 F1 T1 known f id = true ->
    flow_reach2 F (poisoned_tables F T) known f id = true.

(* At each call of unknown arity of [e] of a callee [f]: [f] is a node of
   no fact of [F1], or the renaming keeps [f] and every code of [up] that
   the flow read off [F] and the tables [T] with poison brings to [f] is
   in the table [cannot_change]. *)
Definition read_link (up : code_id -> bool) (cannot_change : list node)
    (r : list (node * node)) (F : facts) (T : tables) (F1 : facts)
    (e : expr) : bool :=
  forallb
    (fun ap =>
       match ap_callee ap, ap_call_kind ap with
       | Var f, Indirect_unknown_arity =>
         negb (mem_node (Node_variable f) (nodes_of_facts F1))
         || (node_eqb (renamed r (Node_variable f)) (Node_variable f)
             && forallb
                  (fun '(id, _) =>
                     negb (up id
                           && flow_reach2 F (poisoned_tables F T) false f id)
                     || mem_node (Node_code_id id) cannot_change)
                  (bound_code_metadata e))
       | _, _ => true
       end)
    (FlambdaReaperFixFailsSpec.calls_of e).

(* With the check, the link holds for the least tables of the first
   rebuilt unit. *)
Definition read_link_upx_link_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T T1 : tables) (e : expr) (up : code_id -> bool)
    (cannot_change : list node),
    FlambdaReaperLeastSpec.least_solution is_local F1 T1 ->
    analysis_within_read is_local r F1 F T = true ->
    check_closed is_local F T = true ->
    check_local_reads_used is_local F T = true ->
    renaming_ok r e = true ->
    read_link up cannot_change r F T F1 e = true ->
    upx_link up cannot_change F1 T1 e = true.

(* ======================================================================== *)
(* The check from the tables of the unit                                    *)
(* ======================================================================== *)

(* Every call witness of known arity has no any source, and every code
   that it names is named by a call witness of unknown arity of the same
   allocation. *)
Definition witnesses_paired (F : facts) : bool :=
  forallb
    (fun '(a, relation, w) =>
       negb (field_eqb relation (Field_call_witness Known_arity_code_pointer))
       || (negb (mem_node w (f_any_source F))
           && forallb
                (fun '(w', relation', c) =>
                   negb (node_eqb w' w
                         && field_eqb relation' Field_code_id_of_call_witness)
                   || match c with
                      | Node_code_id id => alloc_unknown_code F a id
                      | _ => true
                      end)
                (f_constructor F)))
    (f_constructor F).

(* The check holds where the table is closed, the witnesses are paired,
   the renaming is [renaming_ok] (it keeps the callees, variables of
   [e]), and each call of unknown arity whose callee [f] is a node of [F1]
   is live, with no any source of [f] in [T] (a live call gives its
   callee a use). *)
Definition read_link_of_tables_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (up : code_id -> bool) (r : list (node * node)) (F1 : facts),
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    witnesses_paired (traverse_unit flag u e) = true ->
    renaming_ok r e = true ->
    (∀ (ap : apply_expr) (f : variable),
       ap ∈ FlambdaReaperFixFailsSpec.calls_of e ->
       ap_callee ap = Var f ->
       ap_call_kind ap = Indirect_unknown_arity ->
       mem_node (Node_variable f) (nodes_of_facts F1) = true ->
       ap ∈ live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e
       ∧ mem_node (Node_variable f) (t_any_source T) = false) ->
    read_link up cannot_change r (traverse_unit flag u e) T F1 e = true.

(* So the link holds for the least tables of the first rebuilt unit where
   [analysis_within_read] holds, the table is closed, the witnesses are
   paired, and each call of unknown arity whose callee [f] is a node of
   [F1] is live, with no any source of [f] in [T]. *)
Definition read_tables_upx_link_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (up : code_id -> bool)
    (r : list (node * node)) (F1 : facts),
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    witnesses_paired (traverse_unit flag u e) = true ->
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

(* What the tables give at a callee with any source: at a live call of
   unknown arity of [f], the code named by the witness of unknown arity of
   an allocation [x] that reaches [f] through its usages, or that has any
   usage, is in every closed table, whatever the sources of [f]. *)
Definition unknown_usage_in_table_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (ap : apply_expr) (f : variable)
    (x : node) (id : code_id),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    ap ∈ live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e ->
    ap_callee ap = Var f ->
    ap_call_kind ap = Indirect_unknown_arity ->
    mem_pair x (Node_variable f) (t_usages T) = true
    ∨ mem_node x (t_any_usage T) = true ->
    alloc_unknown_code (traverse_unit flag u e) x id = true ->
    mem_node (Node_code_id id) cannot_change = true.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The statements of FlambdaReaperUnboxingRefinesClosuresUnknownSpec.v
   with the link, with the least tables [T1] of the first rebuilt unit,
   [renaming_ok], [analysis_within_read] and [read_link] in its place (and
   [check_local_reads_used] on the tables of the unit, which
   [read_closed_statement] asks). *)
Definition rebuild_repr_upx_read_refines_cc_statement : Prop :=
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
    read_link up cannot_change r (traverse_unit flag u e) T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_read_observably_statement : Prop :=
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
    read_link up cannot_change r (traverse_unit flag u e) T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_read_local_statement : Prop :=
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
    read_link up cannot_change r (traverse_unit flag u e) T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_read_with_types_refines_cc_statement : Prop :=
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
    read_link up cannot_change r (traverse_unit flag u e) T
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

Definition rebuild_repr_upx_read_with_types_local_statement : Prop :=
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
    read_link up cannot_change r (traverse_unit flag u e) T
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

Definition rebuild_repr_upx_read_with_types_observably_statement : Prop :=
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
    read_link up cannot_change r (traverse_unit flag u e) T
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

(* ======================================================================== *)
(* The examples                                                             *)
(* ======================================================================== *)

(* The counterexample of round cf10 passes the check with no renaming and
   the least tables of its first rebuilt unit, and the link holds. *)
Definition read_link_example_statement : Prop :=
  let e := UnknownClosedExample.unit_expr in
  let F := UnknownClosedExample.facts in
  let T := UnknownClosedExample.tables in
  let cc := UnknownClosedExample.cannot_change in
  let F1 := UnknownClosedExample.facts1 in
  let T1 := UnknownClosedExample.tables1_least in
  FlambdaReaperLeastSpec.least_solution Examples.no_local F1 T1
  ∧ check_local_reads_used Examples.no_local F T = true
  ∧ renaming_ok [] e = true
  ∧ analysis_within_read Examples.no_local [] F1 F T = true
  ∧ witnesses_paired F = true
  ∧ read_link (fun id => Pos.eqb id 54) cc [] F T F1 e = true
  ∧ upx_link (fun id => Pos.eqb id 54) cc F1 T1 e = true.

(* The call of unknown arity of [LinkDeadCallExample] is in code that no
   call enters: its callee [x65] has no use in [T], and so any source in
   the tables with poison, and is a node of no fact of the first rebuilt
   unit, which deletes the code. The unit passes [analysis_within_read]
   with no renaming and [read_link]. *)
Definition read_link_dead_call_example_statement : Prop :=
  let e := LinkDeadCallExample.unit_expr in
  let F := LinkDeadCallExample.facts in
  let T := LinkDeadCallExample.tables in
  let cc := LinkDeadCallExample.cannot_change in
  let F1 := LinkDeadCallExample.facts1 in
  let x65 := Node_variable 65%positive in
  renaming_ok [] e = true
  ∧ analysis_within_read Examples.no_local [] F1 F T = true
  ∧ mem_node x65 (unused_nodes F T) = true
  ∧ mem_node x65 (nodes_of_facts F1) = false
  ∧ read_link (fun id => Pos.eqb id 57) cc [] F T F1 e = true.

(* Where the route fails: a callee with any source. Code 54 reads the
   field 0 of its parameter [x40] and returns it; code 56 returns its
   parameter. The unit calls the closure [x60] of 54 directly with the
   block [x11] of 32 and 5, gives the closure [x62] of 56 to
   [Opaque_identity], whose result [x16] it calls at unknown arity with 1,
   and exits with the sum of the two results. *)
Module AnySourceCalleeExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition add (a b : simple) : named :=
  Prim (Binary (Int_arith Standard_tagged_immediate Add)) [a; b].

Definition code_54 : code :=
  Code [40] 41 3 4 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 50 Value (load 0 (Var 40)) (return_to 3 [Var 50])).

Definition code_56 : code :=
  Code [44] 45 7 8 (make_code_metadata [Singleton Value] [Singleton Value])
    (return_to 7 [Var 44]).

Definition unit_expr : expr :=
  Let_static [Bind_code 54 code_54; Bind_code 56 code_56]
    (Let 11 Value (make_block [int 32; int 5])
       (Let 60 Value (Closure_of_set 70 [(70, 54)] [])
          (Let 62 Value (Closure_of_set 72 [(72, 56)] [])
             (Let 16 Value (Prim (Unary (Opaque_identity Value)) [Var 62])
                (Let_cont_non_recursive 20
                   (Handler [21] (make_handler_metadata [Value])
                      (Let_cont_non_recursive 30
                         (Handler [31] (make_handler_metadata [Value])
                            (Let 32 Value (add (Var 21) (Var 31))
                               (return_to 1 [Var 32])))
                         (Apply
                            {| ap_callee := Var 16;
                               ap_call_kind := Indirect_unknown_arity;
                               ap_args := [int 1]; ap_continuation := 30;
                               ap_exn_continuation := 2;
                               ap_exn_extra_args := [];
                               ap_args_arity := [Singleton Value];
                               ap_return_arity := [Singleton Value] |})))
                   (Apply
                      {| ap_callee := Var 60; ap_call_kind := Direct 54;
                         ap_args := [Var 11]; ap_continuation := 20;
                         ap_exn_continuation := 2; ap_exn_extra_args := [];
                         ap_args_arity := [Singleton Value];
                         ap_return_arity := [Singleton Value] |})))))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match FlambdaReaperLeast.compute_least no_local facts 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

(* The least closed table. *)
Definition cannot_change : list node := derive_cannot_change facts tables.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface
    (first_rebuild Auto interface unit_expr tables cannot_change true).

Definition tables1 : FlambdaReaperGraphSpec.tables :=
  match FlambdaReaperLeast.compute_least no_local facts1 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

(* [dominated] and [to_unbox] of the rules. *)
Definition dominated : list (node * node) := derive_dominated tables.

(* The call of unknown arity. *)
Definition call_16 : apply_expr :=
  {| ap_callee := Var 16; ap_call_kind := Indirect_unknown_arity;
     ap_args := [int 1]; ap_continuation := 30; ap_exn_continuation := 2;
     ap_exn_extra_args := []; ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition to_unbox : list node :=
  derive_to_unbox no_local facts tables cannot_change max_unbox_size false.

End AnySourceCalleeExample.

(* With the least tables of the unit and of its first rebuilt unit, the
   least closed table has 56 and not 54, whose closure reaches no call of
   unknown arity; [x16] has any source in both tables, so that the flow of
   [T1] brings 54 to it: the link fails for the code 54, which unboxes its
   parameter (the rules unbox [x11]), and so do [read_link] and the
   inclusion [unknown_flow_within] of round cf11 ([x16] has any source in
   [T]), while the unit passes [analysis_within_read] with no renaming.
   The unit is not of
   [repr_flow_upx_nr] with [dominated] and [to_unbox] of the rules: the
   call of unknown arity is neither of [repr_call_o] (the flow brings 54
   to its callee) nor of [up_unknown_call] (its argument is a constant,
   given to the parameter that 54 unboxes). *)
Definition read_any_source_callee_example_statement : Prop :=
  let e := AnySourceCalleeExample.unit_expr in
  let F := AnySourceCalleeExample.facts in
  let T := AnySourceCalleeExample.tables in
  let cc := AnySourceCalleeExample.cannot_change in
  let F1 := AnySourceCalleeExample.facts1 in
  let T1 := AnySourceCalleeExample.tables1 in
  let x16 := Node_variable 16%positive in
  let up := fun id => Pos.eqb id 54 in
  ~ unknown_flow_within up F1 T1 F T e
  ∧ FlambdaReaperLeastSpec.least_solution Examples.no_local F T
  ∧ FlambdaReaperLeastSpec.least_solution Examples.no_local F1 T1
  ∧ mem_node (Node_code_id 56%positive) cc = true
  ∧ mem_node (Node_code_id 54%positive) cc = false
  ∧ AnySourceCalleeExample.to_unbox = [Node_variable 11%positive]
  ∧ mem_node x16 (t_any_source T) = true
  ∧ mem_node x16 (t_any_source T1) = true
  ∧ renaming_ok [] e = true
  ∧ analysis_within_read Examples.no_local [] F1 F T = true
  ∧ flow_reach2 F1 T1 false 16%positive 54%positive = true
  ∧ upx_link up cc F1 T1 e = false
  ∧ read_link up cc [] F T F1 e = false
  ∧ repr_flow_upx_nr (fun _ => false) up Examples.no_local F T cc
      (unit_code_deps Auto Examples.interface e)
      AnySourceCalleeExample.dominated AnySourceCalleeExample.to_unbox []
      F1 T1 e
    = false.
