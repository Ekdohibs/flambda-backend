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

(* The plain class of FlambdaReaperUnboxingRefinesWithin4Spec.v with the
   check [analysis_within_needed] of
   FlambdaReaperUnboxingRefinesWithin7Spec.v and no premise on the any
   usage of the constants, which fails; a form of the check that asks a
   parameter a constant only by a call that reaches it; and the arguments
   asked to be kept only at the calls of the first rebuilt unit.

   This file is to be reviewed: [asked_reached], [reached_unused],
   [reached_tables], [reached_constants_ok], [reached_poison_ok],
   [analysis_within_reached], the statements and the examples. The proofs
   are in FlambdaReaperUnboxingRefinesWithin8Proofs.v,
   FlambdaReaperUnboxingRefinesWithin8PoisonProofs.v and
   FlambdaReaperUnboxingRefinesWithin8SimProofs.v, which need no review.

   [asked_constant] takes a parameter of the first rebuilt unit as asked a
   constant at every position where a call of that unit gives a constant
   as an argument, whatever the call and the code of the parameter. A
   unit of the class may then have a node of [needed_unused] whose usages
   are not those of the constants: the parameter, with no use, of code
   that no call reaches, at the position of a constant given to other
   code.
   - [unrelated_parameter_statement]: such a unit meets every premise of
     [plain_analysis_within_rebuilt_kept_statement] of
     FlambdaReaperUnboxingRefinesWithin7Spec.v but the any usage of the
     constants, which it does not have, and fails
     [analysis_within_needed] for every renaming that [renaming_ok]
     allows. The check fails there, not the compiler: the first rebuild
     keeps every argument, and the rules on its facts that alias a
     parameter to the constants are those on the facts of the unit.

   [asked_reached] is [asked_constant] where a parameter is asked a
   constant only as the two rules that alias a parameter to an argument
   ask it: the call that is given the constant is a usage of the witness
   of the parameter ([alias_parameter_usage]), or has the witness as a
   source ([alias_argument_source]), in the tables with poison.
   [analysis_within_reached] is [analysis_within_needed] with
   [reached_unused] and [reached_tables] in place of [needed_unused] and
   [needed_tables].
   - [needed_reached_statement]: [analysis_within_needed] implies
     [analysis_within_reached].
   - [reached_closed_statement], [reached_used_reach_covered_statement]
     and the six flow3 / never statements: those of
     FlambdaReaperUnboxingRefinesWithin7Spec.v with the new check.
   - [plain_analysis_within_reached_kept_statement]: the class passes the
     new check where it passes [analysis_within_rebuilt].
   - [reached_examples_statement]: the unit of
     [unrelated_parameter_statement], and those of [dead_read_statement],
     [unused_parameter_statement] and [unused_constants_statement], none
     of which gives the constants any usage, pass the new check with no
     renaming.

   The arguments: [kept_calls_ok] asks [args_kept] of every call of the
   term of the unit, those in a handler that the first rebuild drops and
   those after a term that it makes [Invalid] included. A call that the
   first rebuild keeps is rebuilt with the same callee, as many arguments
   and a call kind of the same arity, which [args_kept] reads as it reads
   the call of the unit; the premise [unit_calls_ok] of [args_kept] on the
   first rebuilt unit asks it of the calls that the rebuild keeps alone.
   - [plain_analysis_within_rebuilt_first_statement] and the six
     [plain_rebuilt_first_*] flow3 / never statements: those of
     FlambdaReaperUnboxingRefinesWithin7Spec.v with this premise in place
     of [kept_calls_ok]; [plain_analysis_within_reached_first_statement]
     likewise with [analysis_within_reached].
   - [dead_handler_example_statement]: a unit whose handler, never applied,
     calls code whose parameter has no use meets these premises with the
     flag [Auto], fails [kept_calls_ok] of [args_kept], and passes the
     finer check with no renaming.

   FlambdaReaperUnboxingRefinesWithin9Spec.v has a unit of the class with
   no any usage of the constants that fails [analysis_within_reached] for
   every renaming ([asked_reached] asks the reader of a field a constant
   wherever a block gives a constant to a field of the same name), a form
   of the check that asks a reader a constant only by a block that it
   reads, and, for every unit of the class with no premise on the
   constants, either check reduced to its part on the usages of the
   constants. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperLocalFields
  FlambdaReaperLocalFieldsSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin6Spec
  FlambdaReaperUnboxingRefinesWithin7Spec.
Import ListNotations.

(* ======================================================================== *)
(* A parameter at the position of a constant given to other code           *)
(* ======================================================================== *)

(* Code 20 reads a field of its parameter [x30] into [x32], which nothing
   uses, and returns its closure; code 22 returns a field of its parameter
   [x50]. The unit binds the closures [x13] of code 20 and [x14] of code
   22, gives [x13] to [Opaque_identity] (so that code 20 escapes), calls
   [x14] directly with the constant 42 and returns the result, with the
   flag [Auto]. The first rebuild keeps both codes and their parameters,
   and drops the read into [x32]. *)
Module UnrelatedParamExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code20 : code :=
  Code [30] 31 6 7 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 32 Value
       (Prim (Unary (Block_load (Block_access_values None None Any_value)
                       Immutable 0)) [Var 30])
       (return_to 6 [Var 31])).

Definition code22 : code :=
  Code [50] 51 8 9 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 52 Value
       (Prim (Unary (Block_load (Block_access_values None None Any_value)
                       Immutable 0)) [Var 50])
       (return_to 8 [Var 52])).

Definition unit_expr : expr :=
  Let_static [Bind_code 20 code20; Bind_code 22 code22]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let 16 Value (Prim (Unary (Opaque_identity Value)) [Var 13])
          (Let 14 Value (Closure_of_set 41 [(41, 22)] [])
             (Let_cont_non_recursive 5
                (Handler [12] (make_handler_metadata [Value])
                   (return_to 1 [Var 12]))
                (Apply {| ap_callee := Var 14; ap_call_kind := Direct 22;
                          ap_args := [Const (Tagged_immediate 42)];
                          ap_continuation := 5; ap_exn_continuation := 2;
                          ap_exn_extra_args := [];
                          ap_args_arity := [Singleton Value];
                          ap_return_arity := [Singleton Value] |}))))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 80 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node := [Node_code_id 20; Node_code_id 22].

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

End UnrelatedParamExample.

(* The unit meets every premise of
   [plain_analysis_within_rebuilt_kept_statement] but the any usage of the
   constants, which it does not have (nothing gives a constant a use but
   the read of [x50], which is not any usage). The parameter node of code
   20, to which [x30] is aliased, has no use and the usages of [x30] (the
   base of a read with no any usage); the first rebuilt unit has it as a
   parameter at position 0, where it gives code 22 the constant 42, so
   that the node is in [needed_unused] for every renaming that keeps the
   facts of the first rebuilt unit within those of the unit; the usages of
   the constants are those of [x50] alone, and [analysis_within_needed]
   fails. *)
Definition unrelated_parameter_statement : Prop :=
  plain_unit UnrelatedParamExample.unit_expr = true
  ∧ (∀ id : code_id,
       among id (static_names code_ids_bound UnrelatedParamExample.unit_expr)
       = true ->
       mem_node (Node_code_id id) UnrelatedParamExample.cannot_change
       = true)
  ∧ plain_rebuild UnrelatedParamExample.facts
      (solution_of_tables UnrelatedParamExample.tables) true
      (should_preserve_of_flag Auto) UnrelatedParamExample.unit_expr
    = true
  ∧ kept_calls_ok
      (args_kept UnrelatedParamExample.facts
         (solution_of_tables UnrelatedParamExample.tables))
      (solution_of_tables UnrelatedParamExample.tables)
      UnrelatedParamExample.unit_expr
    = true
  ∧ least_solution (fun _ => false) UnrelatedParamExample.facts
      UnrelatedParamExample.tables
  ∧ s_any_usage (solution_of_tables UnrelatedParamExample.tables)
      Node_all_constants
    = false
  ∧ (∀ r : list (node * node),
       renaming_ok r UnrelatedParamExample.unit_expr = true ->
       analysis_within_needed (fun _ => false) r
         UnrelatedParamExample.facts1 UnrelatedParamExample.facts
         UnrelatedParamExample.tables
       = false).

(* ======================================================================== *)
(* Parameters asked a constant only by the calls that reach them            *)
(* ======================================================================== *)

Section Reached.

Variable F : facts.
Variable T : tables.
(* The facts of the first rebuilt unit, renamed. *)
Variable FF : facts.

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation consts := Node_all_constants.

(* [asked_constant] of FlambdaReaperUnboxingRefinesWithin7Spec.v where a
   parameter is asked a constant only by a call that reaches it, as the
   two rules that alias a parameter to an argument ask: [FF] gives the
   constant as an argument at the position of the parameter to a call
   that is a usage of the witness of the parameter, which has no any usage
   ([alias_parameter_usage]), or to a call that has the witness as a
   source and no any source ([alias_argument_source]), in the tables with
   poison. *)
Definition asked_reached (n : node) : bool :=
  existsb (fun '(a, b) => node_eqb a n && node_eqb b consts) (f_alias FF)
  || existsb
       (fun '(_, t, f) => node_eqb t n && node_eqb f consts)
       (f_propagate FF)
  || existsb
       (fun '(_, t, f) => node_eqb t n && node_eqb f consts)
       (f_alias_if_any_source FF)
  || existsb
       (fun '(t, relation, _) =>
          node_eqb t n
          && existsb
               (fun '(_, relation', f) =>
                  field_eqb relation' relation
                  && node_eqb f consts)
               (f_constructor FF))
       (f_accessor FF)
  || existsb
       (fun '(b, i, t) =>
          node_eqb t n
          && existsb
               (fun '(f, i', w) =>
                  node_eqb f consts && Nat.eqb i' i
                  && ((s_usages S b w && negb (s_any_usage S b))
                      || (s_sources S w b && negb (s_any_source P w))))
               (f_argument FF))
       (f_parameter FF).

(* The nodes with no use that a rule on the facts of [FF] may ask aliased
   to the constants, a parameter only by a call that reaches it. *)
Definition reached_unused : list node :=
  filter asked_reached (unused_nodes F T).

(* [needed_tables] with the nodes of [reached_unused]. *)
Definition reached_tables : tables :=
  let U := unused_nodes F T in
  {| t_alias := t_alias T ++ map (fun n => (n, Node_all_constants))
                               reached_unused;
     t_any_usage := t_any_usage T;
     t_any_source := t_any_source T ++ U;
     t_has_usage := t_has_usage T;
     t_has_source := t_has_source T ++ U;
     t_usages := t_usages T;
     t_sources := t_sources T;
     t_reading_field := t_reading_field T;
     t_escaping_field := t_escaping_field T;
     t_field_used := t_field_used T |}.

Variable is_local : field -> bool.

Local Abbreviation Q := (solution_of_tables reached_tables).
Local Abbreviation unused := (fun n => mem_node n (unused_nodes F T)).

(* [needed_constants_ok] with the usages asked of the constants only for
   the nodes of [reached_unused]. *)
Definition reached_constants_ok : bool :=
  s_any_usage P consts
  || forallb
       (fun '(a, u) =>
          negb (mem_node a reached_unused) || s_usages P consts u)
       (t_usages T)
     && forallb
          (fun '(b, relation, f) =>
             negb (node_eqb f consts) || negb (s_any_usage P b)
             || is_local relation)
          (f_constructor FF)
     && forallb
          (fun '(f, _, w) =>
             negb (node_eqb f consts) || negb (s_any_source P w))
          (f_argument FF).

(* [needed_poison_ok] with [reached_constants_ok] and the tables
   [reached_tables]. *)
Definition reached_poison_ok : bool :=
  reached_constants_ok
  && forallb (fun '(c, t, f) => negb (unused c) || s_alias Q t f)
       (f_alias_if_any_source FF)
  && forallb
       (fun '(f, _, b) =>
          (negb (unused f) || s_has_usage P b)
          && (negb (unused b) || s_any_usage P f))
       (f_argument FF)
  && forallb (fun '(b, _, f) => negb (unused f) || s_has_source P b)
       (f_constructor FF)
  && forallb (fun '(_, relation, b) => negb (unused b && is_local relation))
       (f_accessor FF).

End Reached.

(* The check with a parameter asked a constant only by a call that
   reaches it. *)
Definition analysis_within_reached (is_local : field -> bool)
    (r : list (node * node)) (F1 F : facts) (T : tables) : bool :=
  reached_poison_ok F T (rename_facts r F1) is_local
  && facts_poison_ok is_local F T (rename_facts r F1).

(* [analysis_within_needed] implies [analysis_within_reached]. *)
Definition needed_reached_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T : tables),
    analysis_within_needed is_local r F1 F T = true ->
    analysis_within_reached is_local r F1 F T = true.

(* The statements of FlambdaReaperUnboxingRefinesWithin7Spec.v with
   [analysis_within_reached] in place of [analysis_within_needed], and the
   tables [reached_tables] in place of [needed_tables]. *)
Definition reached_closed_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T : tables),
    analysis_within_reached is_local r F1 F T = true ->
    check_closed is_local F T = true ->
    check_local_reads_used is_local F T = true ->
    closed is_local (graph_of_facts F1)
      (solution_of_tables
         (pull_tables r (reached_tables F T (rename_facts r F1))))
    ∧ local_reads_used is_local (graph_of_facts F1)
        (solution_of_tables
           (pull_tables r (reached_tables F T (rename_facts r F1)))).

Definition reached_used_reach_covered_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T : tables) (e : expr),
    renaming_ok r e = true ->
    analysis_within_reached is_local r F1 F T = true ->
    used_reach_covered F T F1
      (pull_tables r (reached_tables F T (rename_facts r F1))) e
    = true.

Definition reached_flow3_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_reached is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition reached_flow3_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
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
    renaming_ok r e = true ->
    analysis_within_reached is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition reached_flow3_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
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
    renaming_ok r e = true ->
    analysis_within_reached is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition reached_never_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_reached is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition reached_never_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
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
    renaming_ok r e = true ->
    analysis_within_reached is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition reached_never_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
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
    renaming_ok r e = true ->
    analysis_within_reached is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

(* The plain class passes the check where
   [plain_analysis_within_rebuilt_kept_statement] of
   FlambdaReaperUnboxingRefinesWithin7Spec.v says that it passes
   [analysis_within_rebuilt]. *)
Definition plain_analysis_within_reached_kept_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    kept_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (solution_of_tables T) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_reached (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* The unit of [unrelated_parameter_statement], which fails
   [analysis_within_needed] for every renaming, passes
   [analysis_within_reached] with no renaming: the call that gives the
   constant 42 reaches the parameter of code 22, not that of code 20. The
   units of [dead_read_needed_statement] and [unused_parameter_statement]
   of FlambdaReaperUnboxingRefinesWithin7Spec.v and of
   [unused_constants_statement] of FlambdaReaperUnboxingRefinesWithin5Spec.v,
   with no any usage of the constants either, pass it with no renaming. *)
Definition reached_examples_statement : Prop :=
  analysis_within_reached (fun _ => false) [] UnrelatedParamExample.facts1
    UnrelatedParamExample.facts UnrelatedParamExample.tables
  = true
  ∧ analysis_within_reached (fun _ => false) [] DeadReadExample.facts1
      DeadReadExample.facts DeadReadExample.tables
    = true
  ∧ analysis_within_reached (fun _ => false) [] UnusedParamExample.facts1
      UnusedParamExample.facts UnusedParamExample.tables
    = true
  ∧ analysis_within_reached (fun _ => false) [] ConstantsExample.facts1
      ConstantsExample.facts ConstantsExample.tables
    = true.

(* ======================================================================== *)
(* The arguments of the calls of the first rebuilt unit                     *)
(* ======================================================================== *)

(* [plain_analysis_within_rebuilt_kept_statement] of
   FlambdaReaperUnboxingRefinesWithin7Spec.v with the arguments asked to be
   kept only at the calls of the first rebuilt unit: [kept_calls_ok] asks
   them also of the calls in a handler that the first rebuild drops and of
   those after a term that it makes [Invalid]. *)
Definition plain_analysis_within_rebuilt_first_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_rebuilt (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* The statements of FlambdaReaperUnboxingRefinesWithin3Spec.v with the
   premises of [plain_analysis_within_rebuilt_first_statement] in place of
   [renaming_ok] and [analysis_within], with no local field. *)
Definition plain_rebuilt_first_flow3_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_rebuilt_first_flow3_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_rebuilt_first_flow3_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_rebuilt_first_never_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_rebuilt_first_never_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_rebuilt_first_never_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

(* [plain_analysis_within_reached_kept_statement] with the arguments asked
   to be kept only at the calls of the first rebuilt unit. *)
Definition plain_analysis_within_reached_first_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_reached (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* A unit of the class whose term binds a handler that it never applies,
   which calls the code 20 directly with a variable as the argument; the
   parameter [x30] of the code has no use, and the code escapes through
   [Opaque_identity]. The unit returns a constant, with the flag [Auto]. The
   first rebuild drops the handler, and with it the call. *)
Module DeadHandlerExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code20 : code :=
  Code [30] 31 6 7 (make_code_metadata [Singleton Value] [Singleton Value])
    (return_to 6 [Var 31]).

Definition unit_expr : expr :=
  Let_static [Bind_code 20 code20]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let 16 Value (Prim (Unary (Opaque_identity Value)) [Var 13])
          (Let_cont_non_recursive 5
             (Handler [12] (make_handler_metadata [Value])
                (Apply {| ap_callee := Var 13; ap_call_kind := Direct 20;
                          ap_args := [Var 12];
                          ap_continuation := 1; ap_exn_continuation := 2;
                          ap_exn_extra_args := [];
                          ap_args_arity := [Singleton Value];
                          ap_return_arity := [Singleton Value] |}))
             (return_to 1 [Const (Tagged_immediate 0)])))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 60 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node := [Node_code_id 20].

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

End DeadHandlerExample.

(* The unit meets every premise of
   [plain_analysis_within_rebuilt_first_statement] with the flag [Auto],
   but not [kept_calls_ok] of [args_kept], which
   [plain_analysis_within_rebuilt_kept_statement] asks: it fails at the
   call of the handler that the first rebuild drops, whose argument goes
   to the parameter [x30] with no use. It passes the finer check with no
   renaming. *)
Definition dead_handler_example_statement : Prop :=
  plain_unit DeadHandlerExample.unit_expr = true
  ∧ (∀ id : code_id,
       among id (static_names code_ids_bound DeadHandlerExample.unit_expr)
       = true ->
       mem_node (Node_code_id id) DeadHandlerExample.cannot_change = true)
  ∧ plain_rebuild DeadHandlerExample.facts
      (solution_of_tables DeadHandlerExample.tables) true
      (should_preserve_of_flag Auto) DeadHandlerExample.unit_expr
    = true
  ∧ unit_calls_ok
      (args_kept DeadHandlerExample.facts
         (solution_of_tables DeadHandlerExample.tables))
      DeadHandlerExample.first
    = true
  ∧ kept_calls_ok
      (args_kept DeadHandlerExample.facts
         (solution_of_tables DeadHandlerExample.tables))
      (solution_of_tables DeadHandlerExample.tables)
      DeadHandlerExample.unit_expr
    = false
  ∧ least_solution (fun _ => false) DeadHandlerExample.facts
      DeadHandlerExample.tables
  ∧ s_any_usage (solution_of_tables DeadHandlerExample.tables)
      Node_all_constants
    = true
  ∧ analysis_within_rebuilt (fun _ => false) [] DeadHandlerExample.facts1
      DeadHandlerExample.facts DeadHandlerExample.tables
    = true.
