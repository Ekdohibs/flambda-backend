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

(* The tables of the compiler's schedule with the rule of the fix of local
   fields (FlambdaReaperLocalFields.v), and the statements of the rebuild
   with local fields for them.

   This file is to be reviewed: [concludes_local], against
   FlambdaReaperScheduleSpec.concludes, of which it has the constructors,
   and the rule of the fix (FlambdaReaperLeastSpec.derivable_local);
   [next_stage_local], [reached_local] and [schedule_solution_local],
   against [next_stage], [reached] and [schedule_solution] of
   FlambdaReaperScheduleSpec.v; and the statements. The proofs are
   FlambdaReaperScheduleLocalProofs.v, which needs no review.

   The rule of the fix ([local_reads_used]: a read of a local field off a
   node with any source gives that node [has_usage]) is one of the rules
   [local_rules] of points_to_analysis.ml with the fix, of the priority
   [let$], with no guard. The stages of the schedule with the fix are the
   tables reached from the tables with no tuple by steps of the rules of
   either priority, the rule of the fix among the rules [let$]
   ([reached_local]); its tables are those reached and closed under the
   rules with the fix ([check_closed_local], [schedule_solution_local]).
   The run of the compiler with the fix, rounds of the two saturations
   until one adds nothing ([schedule_run_local]), ends in such tables
   ([make_schedule_local_solution_statement]), and so do the tables of
   FlambdaReaperLocalFields.inflate_local where they are closed
   ([inflate_local_schedule_statement]).

   What such tables give of the checks that the statements of the rebuild
   ask: the rule of the fix concludes only [has_usage], and no proof of
   the checks for the tables of the schedule
   (FlambdaReaperScheduleProofs.v) inverts the conclusion of [has_usage],
   so that each holds as it is for the tables of the schedule with the fix
   ([schedule_local_field_used_exact_statement],
   [schedule_local_apply_widgets_statement],
   [schedule_local_unboxed_reads_statement]). The statements of the
   rebuild with local fields for such tables
   ([schedule_rebuild_refines_observably_local_statement] and the others
   of that name) are those of FlambdaReaperLeastSpec.v for a least
   solution of the rules with the fix
   ([least_rebuild_refines_observably_local_statement] and the others),
   with the tables of the schedule with the fix in its place: no premise
   on the local fields or the projections of the unit. The two units of
   FlambdaReaperLocalFieldsSpec.v, which read a local value slot, are
   instances with the tables of [inflate_local]
   ([schedule_local_examples_statement]). Nothing is found false. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperFlowSpec FlambdaReaperRebuild
  FlambdaReaperRebuildSpec FlambdaReaperCallingConventions
  FlambdaReaperCallingConventionsSpec FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperLeast
  FlambdaReaperLeastSpec FlambdaReaperLocalFields.
From OxCamlFlambda2 Require FlambdaReaperLocalFieldsSpec.
Import ListNotations.

(* ======================================================================== *)
(* A step of the schedule with the fix                                      *)
(* ======================================================================== *)

Section Conclusion_local.

Variable is_local : field -> bool.
Variable G : graph.
(* Whether the rules [let$] and the rules [let$$] apply. *)
Variable first second : bool.
(* The tuples so far, which the premises and the guards read. *)
Variable S : solution.

(* What one rule concludes_local from the tuples of [S], a constructor for each
   of FlambdaReaperLeastSpec.derivable, in its order, with the priority
   of the rule of points_to_analysis.ml that it is. *)
Inductive concludes_local : atom -> Prop :=
  (* alias_rules *)
  | cnl_alias_input : ∀ to_ from,
      g_alias G to_ from -> concludes_local (Atom_alias to_ from)
  | cnl_alias_propagate : ∀ if_used to_ from,
      first = true ->
      s_any_usage S if_used = true -> g_propagate G if_used to_ from ->
      concludes_local (Atom_alias to_ from)
  | cnl_alias_if_any_source : ∀ if_any_source to_ from,
      first = true ->
      s_any_source S if_any_source = true ->
      g_alias_if_any_source G if_any_source to_ from ->
      concludes_local (Atom_alias to_ from)
  | cnl_alias_constructor_usage : ∀ base base_use relation to_ from,
      second = true ->
      g_constructor G base relation from ->
      s_usages S base base_use = true -> s_any_usage S base = false ->
      g_accessor G to_ relation base_use ->
      concludes_local (Atom_alias to_ from)
  | cnl_alias_local_constructor_usage : ∀ base base_use relation to_ from,
      second = true ->
      is_local relation = true ->
      g_constructor G base relation from ->
      s_usages S base base_use = true ->
      g_accessor G to_ relation base_use ->
      concludes_local (Atom_alias to_ from)
  | cnl_alias_parameter_usage : ∀ base base_use relation to_ from,
      second = true ->
      g_parameter G base relation to_ ->
      s_usages S base base_use = true -> s_any_usage S base = false ->
      g_argument G from relation base_use ->
      concludes_local (Atom_alias to_ from)
  | cnl_alias_accessor_source : ∀ base base_source relation to_ from,
      second = true ->
      g_accessor G to_ relation base ->
      s_sources S base base_source = true -> s_any_source S base = false ->
      g_constructor G base_source relation from ->
      concludes_local (Atom_alias to_ from)
  | cnl_alias_local_accessor_source : ∀ base base_source relation to_ from,
      second = true ->
      is_local relation = true ->
      g_accessor G to_ relation base ->
      s_sources S base base_source = true ->
      g_constructor G base_source relation from ->
      concludes_local (Atom_alias to_ from)
  | cnl_alias_escaping_reading : ∀ relation to_ from,
      first = true ->
      s_escaping_field S relation from = true ->
      s_reading_field S relation to_ = true ->
      concludes_local (Atom_alias to_ from)
  | cnl_alias_argument_source : ∀ base base_source relation to_ from,
      second = true ->
      g_argument G from relation base ->
      s_sources S base base_source = true -> s_any_source S base = false ->
      g_parameter G base_source relation to_ ->
      concludes_local (Atom_alias to_ from)
  (* has_usage_rules *)
  | cnl_has_usage_any : ∀ x,
      first = true ->
      s_any_usage S x = true -> concludes_local (Atom_has_usage x)
  | cnl_has_usage_alias : ∀ to_ from,
      first = true ->
      s_has_usage S to_ = true -> s_alias S to_ from = true ->
      concludes_local (Atom_has_usage from)
  | cnl_has_usage_accessor : ∀ to_ relation base,
      second = true ->
      s_has_usage S to_ = true -> g_accessor G to_ relation base ->
      concludes_local (Atom_has_usage base)
  | cnl_has_usage_argument : ∀ from relation base,
      second = true ->
      s_has_source S from = true -> g_argument G from relation base ->
      concludes_local (Atom_has_usage base)
  (* has_source_rules *)
  | cnl_has_source_any : ∀ x,
      first = true ->
      s_any_source S x = true -> concludes_local (Atom_has_source x)
  | cnl_has_source_alias : ∀ from to_,
      first = true ->
      s_has_source S from = true -> s_alias S to_ from = true ->
      concludes_local (Atom_has_source to_)
  | cnl_has_source_constructor : ∀ from relation base,
      second = true ->
      s_has_source S from = true -> g_constructor G base relation from ->
      concludes_local (Atom_has_source base)
  | cnl_has_source_function_slot : ∀ from relation base,
      second = true ->
      g_constructor G base relation from -> is_function_slot relation = true ->
      concludes_local (Atom_has_source base)
  | cnl_has_source_parameter : ∀ to_ relation base,
      second = true ->
      s_has_usage S to_ = true -> g_parameter G base relation to_ ->
      concludes_local (Atom_has_source base)
  (* any_usage_rules *)
  | cnl_any_usage_use : ∀ to_ from,
      first = true ->
      s_has_usage S to_ = true -> g_use G to_ from ->
      concludes_local (Atom_any_usage from)
  | cnl_any_usage_alias : ∀ to_ from,
      first = true ->
      s_any_usage S to_ = true -> s_alias S to_ from = true ->
      concludes_local (Atom_any_usage from)
  | cnl_any_usage_constructor : ∀ base relation from,
      first = true ->
      s_any_usage S base = true -> g_constructor G base relation from ->
      is_local relation = false -> concludes_local (Atom_any_usage from)
  | cnl_any_usage_argument : ∀ base relation from,
      first = true ->
      s_any_source S base = true -> g_argument G from relation base ->
      concludes_local (Atom_any_usage from)
  (* any_source_rules *)
  | cnl_any_source_input : ∀ x,
      g_any_source G x -> concludes_local (Atom_any_source x)
  | cnl_any_source_zero_alloc : ∀ x,
      first = true ->
      g_zero_alloc_source G x -> concludes_local (Atom_any_source x)
  | cnl_any_source_if_used : ∀ if_used x,
      first = true ->
      s_any_usage S if_used = true -> g_any_source_if_used G if_used x ->
      concludes_local (Atom_any_source x)
  | cnl_any_source_alias : ∀ from to_,
      first = true ->
      s_alias S to_ from = true -> s_any_source S from = true ->
      concludes_local (Atom_any_source to_)
  | cnl_any_source_parameter : ∀ base relation to_,
      first = true ->
      s_any_usage S base = true -> g_parameter G base relation to_ ->
      concludes_local (Atom_any_source to_)
  | cnl_any_source_accessor : ∀ base relation to_,
      first = true ->
      s_any_source S base = true -> g_accessor G to_ relation base ->
      is_local relation = false -> concludes_local (Atom_any_source to_)
  | cnl_any_source_use : ∀ from to_,
      first = true ->
      s_has_source S from = true -> g_use G to_ from ->
      concludes_local (Atom_any_source to_)
  (* The input [any_usage]. *)
  | cnl_any_usage_input : ∀ x,
      g_any_usage G x -> concludes_local (Atom_any_usage x)
  (* usages_rules, with the guard of [nontop_usages] *)
  | cnl_usages_accessor : ∀ to_ relation base,
      second = true ->
      g_accessor G to_ relation base -> s_any_usage S base = false ->
      concludes_local (Atom_usages base base)
  | cnl_usages_argument : ∀ from relation base,
      second = true ->
      g_argument G from relation base -> s_any_usage S base = false ->
      concludes_local (Atom_usages base base)
  | cnl_usages_alias : ∀ to_ from usage,
      second = true ->
      s_usages S to_ usage = true -> s_any_usage S to_ = false ->
      s_alias S to_ from = true -> s_any_usage S from = false ->
      concludes_local (Atom_usages from usage)
  (* sources_rules, with the guard of [nontop_sources] *)
  | cnl_sources_constructor : ∀ from relation base,
      second = true ->
      g_constructor G base relation from -> s_any_source S base = false ->
      concludes_local (Atom_sources base base)
  | cnl_sources_parameter : ∀ to_ relation base,
      second = true ->
      g_parameter G base relation to_ -> s_any_source S base = false ->
      concludes_local (Atom_sources base base)
  | cnl_sources_alias : ∀ from to_ source,
      second = true ->
      s_sources S from source = true -> s_any_source S from = false ->
      s_alias S to_ from = true -> s_any_source S to_ = false ->
      concludes_local (Atom_sources to_ source)
  (* local_rules *)
  | cnl_escaping_field_rule : ∀ base relation from,
      first = true ->
      s_any_usage S base = true -> g_constructor G base relation from ->
      is_local relation = true ->
      concludes_local (Atom_escaping_field relation from)
  | cnl_reading_field_rule : ∀ base relation to_,
      first = true ->
      s_any_source S base = true -> g_accessor G to_ relation base ->
      is_local relation = true ->
      concludes_local (Atom_reading_field relation to_)
  (* post_processing_rules: [field_of_constructor_is_used] *)
  | cnl_field_used_any_usage : ∀ base relation from,
      g_constructor G base relation from ->
      s_any_usage S base = true -> is_local relation = false ->
      concludes_local (Atom_field_used base relation)
  | cnl_field_used_usage : ∀ base relation from usage v,
      g_constructor G base relation from ->
      s_usages S base usage = true -> g_accessor G v relation usage ->
      s_has_usage S v = true ->
      concludes_local (Atom_field_used base relation)
  | cnl_field_used_reading : ∀ base relation from x,
      g_constructor G base relation from ->
      s_any_usage S base = true ->
      s_reading_field S relation x = true ->
      s_has_usage S x = true ->
      concludes_local (Atom_field_used base relation)
  | cnl_field_used_local_source : ∀ usage base relation from v,
      g_constructor G base relation from ->
      s_sources S usage base = true -> is_local relation = true ->
      s_any_usage S base = true -> g_accessor G v relation usage ->
      s_has_usage S v = true ->
      concludes_local (Atom_field_used base relation)
  (* the rule of the fix, the last of local_rules *)
  | cnl_has_usage_local_reading : ∀ base relation to_,
      first = true ->
      s_any_source S base = true -> g_accessor G to_ relation base ->
      is_local relation = true -> concludes_local (Atom_has_usage base).

End Conclusion_local.

(* [U'] is [U] with every conclusion of the rules with the fix of the
   priorities selected, on [U], and nothing else. *)
Definition next_stage_local (is_local : field -> bool) (F : facts)
    (first second : bool) (U U' : tables) : Prop :=
  ∀ a : atom,
    holds (solution_of_tables U') a = true
    <-> holds (solution_of_tables U) a = true
        ∨ concludes_local is_local (graph_of_facts F) first second
            (solution_of_tables U) a.

(* The stages of the schedule with the fix. *)
Inductive reached_local (is_local : field -> bool) (F : facts)
    : tables -> Prop :=
  | reached_local_empty : reached_local is_local F empty_tables
  | reached_local_next : ∀ (first second : bool) (U U' : tables),
      reached_local is_local F U ->
      next_stage_local is_local F first second U U' ->
      reached_local is_local F U'.

(* The tables where the schedule with the fix stops: reached, and closed
   under the rules with the fix. *)
Definition schedule_solution_local (is_local : field -> bool) (F : facts)
    (T : tables) : Prop :=
  reached_local is_local F T ∧ check_closed_local is_local F T = true.

(* A saturation of the rules with the fix of the selected priorities from
   [U]: steps until one adds nothing; [U'] is where it stops. *)
Inductive saturation_local (is_local : field -> bool) (F : facts)
    (first second : bool) : tables -> tables -> Prop :=
  | saturation_local_done : ∀ U : tables,
      next_stage_local is_local F first second U U ->
      saturation_local is_local F first second U U
  | saturation_local_step : ∀ U U' U'' : tables,
      next_stage_local is_local F first second U U' ->
      saturation_local is_local F first second U' U'' ->
      saturation_local is_local F first second U U''.

(* The compiler's schedule with the fix: rounds of a saturation of the
   rules [let$] (the rule of the fix among them) then of the rules
   [let$$], until a round adds nothing. *)
Inductive schedule_run_local (is_local : field -> bool) (F : facts)
    : tables -> tables -> Prop :=
  | run_local_stop : ∀ U : tables,
      next_stage_local is_local F true false U U ->
      next_stage_local is_local F false true U U ->
      schedule_run_local is_local F U U
  | run_local_round : ∀ U U1 U2 U' : tables,
      saturation_local is_local F true false U U1 ->
      saturation_local is_local F false true U1 U2 ->
      schedule_run_local is_local F U2 U' ->
      schedule_run_local is_local F U U'.

(* The tables where the run of the schedule with the fix stops are a
   solution of it. *)
Definition make_schedule_local_solution_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables),
    schedule_run_local is_local F empty_tables T ->
    schedule_solution_local is_local F T.

(* The tables of FlambdaReaperLocalFields.inflate_local, which steps with
   the rules with the fix of both priorities, are a solution of the
   schedule with the fix when they are closed under those rules. *)
Definition inflate_local_schedule_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (fuel : nat),
    check_closed_local is_local F (inflate_local is_local F fuel empty_tables)
    = true ->
    schedule_solution_local is_local F
      (inflate_local is_local F fuel empty_tables).

(* ======================================================================== *)
(* The checks                                                               *)
(* ======================================================================== *)

Definition schedule_local_field_used_exact_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables),
    schedule_solution_local is_local F T ->
    check_field_used_exact is_local F T = true.

Definition schedule_local_apply_widgets_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables),
    is_local_slots_only is_local ->
    schedule_solution_local is_local F T ->
    check_widgets_read_only F = true ->
    check_apply_widgets F T = true.

Definition schedule_local_unboxed_reads_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (cannot_change : list node) (max_unbox_size : nat)
    (lambda_lifting : bool),
    schedule_solution_local is_local F T ->
    check_reads_read_only is_local F (derive_dominated T)
      (derive_to_unbox is_local F T cannot_change max_unbox_size
         lambda_lifting)
    = true ->
    check_unboxed_reads F T (derive_dominated T)
      (derive_to_unbox is_local F T cannot_change max_unbox_size
         lambda_lifting)
    = true.

(* ======================================================================== *)
(* The statements of the rebuild with local fields                         *)
(* ======================================================================== *)

Definition schedule_rebuild_refines_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    schedule_solution_local is_local (traverse_unit flag u e) T ->
    program_refines_observably e
      (rebuild_unit_from_tables (traverse_unit flag u e) T
         preserve_direct_calls e).

Definition schedule_rebuild_cc_refines_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    schedule_solution_local is_local (traverse_unit flag u e) T ->
    check_widgets_read_only (traverse_unit flag u e) = true ->
    program_refines_observably e
      (rebuild_unit_cc_from_tables (traverse_unit flag u e) T
         (derive_cannot_change (traverse_unit flag u e) T)
         (unit_code_deps flag u e) preserve_direct_calls e).

Definition schedule_rebuild_unbox_refines_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (max_unbox_size : nat)
    (lambda_lifting preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    static_constants (unit_codes e) e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    schedule_solution_local is_local (traverse_unit flag u e) T ->
    local_unboxing (traverse_unit flag u e) T (derive_dominated T)
      (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
         lambda_lifting)
      e
    = true ->
    check_reads_read_only is_local (traverse_unit flag u e)
      (derive_dominated T)
      (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
         lambda_lifting)
    = true ->
    program_refines_observably e
      (rebuild_unit_unbox (traverse_unit flag u e) T
         (derive_cannot_change (traverse_unit flag u e) T)
         (unit_code_deps flag u e) (derive_dominated T)
         (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
            lambda_lifting)
         preserve_direct_calls e).

Definition schedule_rebuild_cc_auto_refines_observably_local_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    schedule_solution_local is_local (traverse_unit Auto u e) T ->
    program_refines_observably e
      (rebuild_unit_cc_from_tables (traverse_unit Auto u e) T
         (derive_cannot_change (traverse_unit Auto u e) T)
         (unit_code_deps Auto u e) preserve_direct_calls e).

Definition schedule_rebuild_unbox_bound_once_observably_local_statement : Prop
  :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (max_unbox_size : nat)
    (lambda_lifting preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    static_constants (unit_codes e) e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    variables_bound_once e = true ->
    schedule_solution_local is_local (traverse_unit flag u e) T ->
    local_unboxing (traverse_unit flag u e) T (derive_dominated T)
      (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
         lambda_lifting)
      e
    = true ->
    program_refines_observably e
      (rebuild_unit_unbox (traverse_unit flag u e) T
         (derive_cannot_change (traverse_unit flag u e) T)
         (unit_code_deps flag u e) (derive_dominated T)
         (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
            lambda_lifting)
         preserve_direct_calls e).

(* ======================================================================== *)
(* The units with local fields                                              *)
(* ======================================================================== *)

(* The two units of FlambdaReaperLocalFieldsSpec.v, which read the local
   value slot 60 (that of FlambdaReaperFlowSpec
   .local_slot_counterexample_statement and [NestedSlot]), with the
   tables of [inflate_local]: they are solutions of the schedule with the
   fix, and the rebuild refines each unit (with no premise on its local
   fields or projections). *)
Definition schedule_local_examples_statement : Prop :=
  ∀ e : expr,
    e ∈ [LocalSlotCounterexample.unit_expr;
         FlambdaReaperLocalFieldsSpec.NestedSlot.unit_expr] ->
    let F := traverse_unit Never LocalSlotCounterexample.interface e in
    let T := inflate_local LocalSlotCounterexample.is_local F 100
               empty_tables in
    schedule_solution_local LocalSlotCounterexample.is_local F T
    ∧ ∀ preserve_direct_calls : bool,
        program_refines_observably e
          (rebuild_unit_from_tables F T preserve_direct_calls e).
