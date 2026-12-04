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

(* The link read off the usages of the first rebuilt unit
   (FlambdaReaperUnboxingRefinesClosuresUsageUpSpec.usage_run_link) from
   the tables of the unit, and the statements of that file with them in
   its place.

   This file is to be reviewed: [known_witnesses_quiet],
   [calls_unknown_live] and the statements. The proofs are in
   FlambdaReaperUnboxingRefinesClosuresUsageTablesProofs.v, which needs no
   review.

   The link asks, at each call of unknown arity of the unit of a callee
   [f], that every code of [up] that the usages of the facts [F1] and the
   tables [T1] of the first rebuilt unit bring to [f] be in the table:
   the code named by the witness of unknown arity, or of known arity, of
   an allocation [x] that has [f] among its usages in [T1] or has any
   usage there, and every code where that witness of known arity has any
   source in [T1]. The route is that of
   FlambdaReaperUnboxingRefinesClosuresReadSpec.v, through
   [analysis_within_read]: the rules derive each tuple of [T1], a least
   solution or the tables of the schedule
   (FlambdaReaperScheduleSpec.schedule_derivable_statement), so that a
   usage of [T1] is one, or any usage, in every table closed for [F1]
   (FlambdaReaperUnboxingRefinesClosuresReadProofs.derivable_covered),
   among which the tables pulled from [read_tables]; their usages and any
   usages are those of the tables [T] of the unit at the renamed nodes,
   and the witnesses of [F1], renamed, those of the facts [F] of the
   unit. So [x], renamed, has [f] among its usages in [T] or any usage
   there, and its witness of unknown arity names the code; where the
   witnesses of [F] are paired (each closure of the unit of code that the
   unit binds, FlambdaReaperUnboxingRefinesClosuresPairedSpec
   .closures_resolved), so does it where its witness of known arity
   does. At a live call, every closed table, with the table
   [cannot_change] closed, has that code in the table
   (FlambdaReaperUnboxingRefinesClosuresReadSpec
   .unknown_usage_in_table_statement).

   What the tables of the unit do not give: a witness of known arity with
   any source in [T1], which brings every code. The tables pulled from
   [read_tables] give any source to every node of no use in [T] (the
   poison), and a witness of known arity of a closure called only at
   unknown arity has none; so this is read off [F1] instead: no fact of
   [F1] puts anything into a node that a constructor of the field of
   known arity holds, nor gives it any source ([known_witnesses_quiet]),
   and then the rules give it no any source, whatever the guards
   ([quiet_no_any_source_statement]). The traversal of a unit whose
   closures are each of code that it binds passes the check
   ([traverse_known_witnesses_quiet_statement]): the witness of known
   arity of a closure is that of a code dep, into which the traversal
   puts nothing but its constructors, and the witnesses are paired. The
   calls of unknown arity whose callee is a node of [F1] are asked to be
   live in [T] ([calls_unknown_live]), as in
   FlambdaReaperUnboxingRefinesClosuresReadSpec.v: a callee that is a
   node of no fact of [F1] has no usage there; an allocation with any
   usage brings its code to every callee, the dead calls included, but
   its witness of unknown arity then has a use, so that its code is in
   the table whatever the calls.

   The statements: [usage_run_link_of_tables_statement] (the link, with
   the tables of the schedule on the first rebuilt unit),
   [usage_run_link_of_least_tables_statement] (with its least tables),
   and [rebuild_repr_usage_tables_refines_cc_statement] and the others of
   that name, the six statements of
   FlambdaReaperUnboxingRefinesClosuresUsageUpSpec.v with the tables of
   the schedule on the first rebuilt unit and these premises in place of
   the link, [closures_resolved] of the first rebuilt unit for the
   check of its witnesses. The example ([usage_tables_example_statement]):
   [BlockResultExample] of FlambdaReaperUnboxingRefinesClosuresUsageUpSpec.v
   meets these premises with its least tables and no renaming, and its
   first rebuilt unit has its closures of code that it binds. *)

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
  FlambdaReaperLeastSpec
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
  FlambdaReaperUnboxingRefinesClosuresPairedSpec
  FlambdaReaperUnboxingRefinesClosuresUsageSpec
  FlambdaReaperUnboxingRefinesClosuresUsageRunSpec
  FlambdaReaperUnboxingRefinesClosuresUsageUpSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperTypes FlambdaReaperTypesSpec FlambdaStaticsInScopeSpec
  FlambdaReaperFixFailsSpec FlambdaReaperScheduleSpec.
Import ListNotations.

(* ======================================================================== *)
(* The checks                                                               *)
(* ======================================================================== *)

(* No fact of [F] puts anything into a node that a constructor of the
   field of known arity holds, nor gives it any source: it is the [to_]
   of no alias, use, read, parameter, propagation or alias if any source,
   and has no any source as an input, by [any_source_if_used] or as a
   source of zero allocation. *)
Definition known_witnesses_quiet (F : facts) : bool :=
  forallb
    (fun '(_, relation, w) =>
       negb (field_eqb relation (Field_call_witness Known_arity_code_pointer))
       || (forallb (fun '(to_, _) => negb (node_eqb to_ w)) (f_alias F)
           && forallb (fun '(to_, _) => negb (node_eqb to_ w)) (f_use F)
           && forallb (fun '(to_, _, _) => negb (node_eqb to_ w))
                (f_accessor F)
           && forallb (fun '(_, _, to_) => negb (node_eqb to_ w))
                (f_parameter F)
           && forallb (fun '(_, to_, _) => negb (node_eqb to_ w))
                (f_propagate F)
           && forallb (fun '(_, to_, _) => negb (node_eqb to_ w))
                (f_alias_if_any_source F)
           && forallb (fun '(_, x) => negb (node_eqb x w))
                (f_any_source_if_used F)
           && negb (mem_node w (f_any_source F))
           && negb (mem_node w (f_zero_alloc_source F))))
    (f_constructor F).

(* Each call of unknown arity of [e] whose callee is a node of [F1] is
   live in [T]: outside code, or in code whose code id has any usage. *)
Definition calls_unknown_live (T : tables) (F1 : facts) (e : expr) : Prop :=
  ∀ (ap : apply_expr) (f : variable),
    ap ∈ FlambdaReaperFixFailsSpec.calls_of e ->
    ap_callee ap = Var f ->
    ap_call_kind ap = Indirect_unknown_arity ->
    mem_node (Node_variable f) (nodes_of_facts F1) = true ->
    ap ∈ live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e.

(* Where the check holds, the rules give a witness of known arity no any
   source, whatever the guards. *)
Definition quiet_no_any_source_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (S : solution) (x w : node),
    known_witnesses_quiet F = true ->
    (x, Field_call_witness Known_arity_code_pointer, w) ∈ f_constructor F ->
    ~ derivable is_local (graph_of_facts F) S (Atom_any_source w).

(* The traversal of a unit whose closures are each of code that the unit
   binds passes the check: the witness of known arity of a closure is the
   one of a code dep, into which the traversal puts nothing but its
   constructors (FlambdaReaperWrapperAutoProofs.KnownWitnesses.unit_known),
   and it has no any source (the witnesses are paired). *)
Definition traverse_known_witnesses_quiet_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr),
    closures_resolved flag u e = true ->
    known_witnesses_quiet (traverse_unit flag u e) = true.

(* ======================================================================== *)
(* The link from the tables of the unit                                     *)
(* ======================================================================== *)

Definition usage_run_link_of_tables_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (up : code_id -> bool)
    (r : list (node * node)) (F1 : facts),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    closures_resolved flag u e = true ->
    FlambdaReaperScheduleSpec.schedule_solution is_local F1 T1 ->
    known_witnesses_quiet F1 = true ->
    renaming_ok r e = true ->
    analysis_within_read is_local r F1 (traverse_unit flag u e) T = true ->
    calls_unknown_live T F1 e ->
    usage_run_link up cannot_change F1 T1 e = true.

Definition usage_run_link_of_least_tables_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (up : code_id -> bool)
    (r : list (node * node)) (F1 : facts),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    closures_resolved flag u e = true ->
    least_solution is_local F1 T1 ->
    known_witnesses_quiet F1 = true ->
    renaming_ok r e = true ->
    analysis_within_read is_local r F1 (traverse_unit flag u e) T = true ->
    calls_unknown_live T F1 e ->
    usage_run_link up cannot_change F1 T1 e = true.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The statements of FlambdaReaperUnboxingRefinesClosuresUsageUpSpec.v
   with the tables of the schedule on the first rebuilt unit, and the
   premises of [usage_run_link_of_tables_statement] in place of the
   link. *)
Definition rebuild_repr_usage_tables_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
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
    repr_usage_run_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    closures_resolved flag u e = true ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 ->
    closures_resolved flag u
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unknown_live T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_usage_tables_observably_statement : Prop :=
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
    repr_usage_run_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    closures_resolved flag u e = true ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 ->
    closures_resolved flag u
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unknown_live T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_usage_tables_local_statement : Prop :=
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
    repr_usage_run_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    closures_resolved flag u e = true ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 ->
    closures_resolved flag u
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unknown_live T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_usage_tables_with_types_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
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
    repr_usage_run_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    closures_resolved flag u e = true ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 ->
    closures_resolved flag u
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unknown_live T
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

Definition rebuild_repr_usage_tables_with_types_local_statement : Prop :=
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
    repr_usage_run_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    closures_resolved flag u e = true ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 ->
    closures_resolved flag u
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unknown_live T
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

Definition rebuild_repr_usage_tables_with_types_observably_statement : Prop :=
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
    repr_usage_run_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    closures_resolved flag u e = true ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 ->
    closures_resolved flag u
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unknown_live T
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

(* [BlockResultExample] of FlambdaReaperUnboxingRefinesClosuresUsageUpSpec.v,
   with the least tables of the unit and of its first rebuilt unit, meets
   the premises of [usage_run_link_of_least_tables_statement] with no
   renaming, so that its link follows from the tables of the unit. *)
Definition usage_tables_example_statement : Prop :=
  let e := BlockResultExample.unit_expr in
  let F := BlockResultExample.facts in
  let T := BlockResultExample.tables in
  let cc := BlockResultExample.cannot_change in
  let F1 := BlockResultExample.facts1 in
  let no_local := FlambdaReaperUnboxing.Examples.no_local in
  check_local_reads_used no_local F T = true
  ∧ check_cc_closed F T cc = true
  ∧ closures_resolved Auto FlambdaReaperUnboxing.Examples.interface e = true
  ∧ known_witnesses_quiet F1 = true
  ∧ renaming_ok [] e = true
  ∧ analysis_within_read no_local [] F1 F T = true
  ∧ calls_unknown_live T F1 e
  ∧ closures_resolved Auto FlambdaReaperUnboxing.Examples.interface
      (first_rebuild Auto FlambdaReaperUnboxing.Examples.interface e T cc
         true)
    = true.
