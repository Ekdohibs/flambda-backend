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

(* The statements of the code age relation of
   FlambdaReaperCodeAgeUnboxingSpec.v that take a least solution (those of
   the reaper with types), for the tables of the compiler's schedule
   (FlambdaReaperScheduleSpec.schedule_solution) in its place.

   This file is to be reviewed: the statements, each a copy of the
   statement of FlambdaReaperCodeAgeUnboxingSpec.v of its name without
   [sched_], with [schedule_solution] in place of [least_solution]
   and the other premises kept. The proofs are
   FlambdaReaperCodeAgeUnboxingScheduleProofs.v, which needs no review.

   Each statement there composes a statement of the reaper with types
   (FlambdaReaperTypesSpec.v, or
   FlambdaReaperUnboxingRefinesClosuresCallsSpec.v for [aged_repr_calls])
   with the relation of the code ages of a
   program that is defined; the statements of the reaper with types hold
   of the tables of the schedule
   (FlambdaReaperTypesScheduleRebuildSpec.v,
   FlambdaReaperUnboxingRefinesClosuresScheduleTypesSpec.v), and so do
   these. Nothing is found false. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaReaperScheduleSpec.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLocalFields FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesHeapSpec
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesOverSpec
  FlambdaReaperUnboxingRefinesOver1Spec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesOver2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesClosuresCallsSpec
  FlambdaReaperTypes FlambdaReaperTypesSpec FlambdaCodeAgeCallsSpec
  FlambdaReaperCodeAgeSpec FlambdaReaperCodeAgeUnboxingSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperNeverReturnsSpec FlambdaStaticsInScopeSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaCodeAgeRelation.
Import ListNotations.

Definition sched_aged_repr_calls_with_types_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (preserve_direct_calls : bool) (nr : code_id -> bool)
    (age_of : static_env -> Code_age_relation.t),
    schedule_solution is_local (traverse_unit flag u e) T ->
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
    repr_calls_unboxing_nr nr is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_defined e ->
    program_refines_observably_aged age_of e
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

Definition sched_aged_repr_calls_with_types_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (preserve_direct_calls : bool) (nr : code_id -> bool)
    (age_of : static_env -> Code_age_relation.t),
    schedule_solution is_local (traverse_unit flag u e) T ->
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
    repr_calls_unboxing_nr nr is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_defined e ->
    program_refines_observably_aged age_of e
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

Definition sched_aged_unbox_with_types_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node)
    (preserve_direct_calls : bool)
    (age_of : static_env -> Code_age_relation.t),
    schedule_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    FlambdaReaperRebuildSpec.static_constants (unit_codes e) e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    FlambdaReaperUnboxingRefinesSpec.local_unboxing (traverse_unit flag u e)
      T dominated to_unbox e
    = true ->
    FlambdaReaperUnboxingRefinesSpec.check_unboxed_reads
      (traverse_unit flag u e) T dominated to_unbox
    = true ->
    program_defined e ->
    program_refines_observably_aged age_of e
      (rebuild_unit_unbox_with_types is_local (traverse_unit flag u e) T
         cannot_change
         (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
         to_unbox preserve_direct_calls e).

Definition sched_aged_unbox_with_types_refines_observably_local_statement : Prop
  :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node)
    (preserve_direct_calls : bool)
    (age_of : static_env -> Code_age_relation.t),
    schedule_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    FlambdaReaperRebuildSpec.static_constants (unit_codes e) e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    FlambdaReaperUnboxingRefinesSpec.local_unboxing (traverse_unit flag u e)
      T dominated to_unbox e
    = true ->
    FlambdaReaperUnboxingRefinesSpec.check_unboxed_reads
      (traverse_unit flag u e) T dominated to_unbox
    = true ->
    program_defined e ->
    program_refines_observably_aged age_of e
      (rebuild_unit_unbox_with_types is_local (traverse_unit flag u e) T
         cannot_change
         (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
         to_unbox preserve_direct_calls e).

Definition sched_aged_unbox_with_types_refines_up_to_heap_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node)
    (preserve_direct_calls : bool)
    (age_of : static_env -> Code_age_relation.t),
    schedule_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_heap_fragment e = true ->
    FlambdaReaperRebuildSpec.static_constants (unit_codes e) e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    FlambdaReaperUnboxingRefinesSpec.local_unboxing (traverse_unit flag u e)
      T dominated to_unbox e
    = true ->
    FlambdaReaperUnboxingRefinesSpec.check_unboxed_reads
      (traverse_unit flag u e) T dominated to_unbox
    = true ->
    program_defined e ->
    program_refines_up_to_heap_aged age_of e
      (rebuild_unit_unbox_with_types is_local (traverse_unit flag u e) T
         cannot_change
         (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
         to_unbox preserve_direct_calls e).

Definition sched_aged_unbox_with_types_refines_up_to_heap_local_statement : Prop
  :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node)
    (preserve_direct_calls : bool)
    (age_of : static_env -> Code_age_relation.t),
    schedule_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    in_heap_fragment e = true ->
    FlambdaReaperRebuildSpec.static_constants (unit_codes e) e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    FlambdaReaperUnboxingRefinesSpec.local_unboxing (traverse_unit flag u e)
      T dominated to_unbox e
    = true ->
    FlambdaReaperUnboxingRefinesSpec.check_unboxed_reads
      (traverse_unit flag u e) T dominated to_unbox
    = true ->
    program_defined e ->
    program_refines_up_to_heap_aged age_of e
      (rebuild_unit_unbox_with_types is_local (traverse_unit flag u e) T
         cannot_change
         (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
         to_unbox preserve_direct_calls e).

Definition sched_aged_unbox_fixed_with_types_observably_nr_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node)
    (preserve_direct_calls : bool) (nr : code_id -> bool)
    (age_of : static_env -> Code_age_relation.t),
    schedule_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    FlambdaReaperCallingConventions.check_cc_closed (traverse_unit flag u e)
      T cannot_change
    = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    FlambdaReaperUnboxingRefinesCallsSpec.calls_unboxing_nr nr
      (traverse_unit flag u e) T cannot_change
      (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
      to_unbox e
    = true ->
    FlambdaReaperUnboxingRefinesSpec.check_unboxed_reads
      (traverse_unit flag u e) T dominated to_unbox
    = true ->
    program_defined e ->
    program_refines_observably_aged age_of e
      (rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change
         (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
         to_unbox [] preserve_direct_calls e).

Definition sched_aged_unbox_fixed_with_types_local_nr_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node)
    (preserve_direct_calls : bool) (nr : code_id -> bool)
    (age_of : static_env -> Code_age_relation.t),
    schedule_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    FlambdaReaperCallingConventions.check_cc_closed (traverse_unit flag u e)
      T cannot_change
    = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    FlambdaReaperUnboxingRefinesCallsSpec.calls_unboxing_nr nr
      (traverse_unit flag u e) T cannot_change
      (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
      to_unbox e
    = true ->
    FlambdaReaperUnboxingRefinesSpec.check_unboxed_reads
      (traverse_unit flag u e) T dominated to_unbox
    = true ->
    program_defined e ->
    program_refines_observably_aged age_of e
      (rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change
         (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
         to_unbox [] preserve_direct_calls e).

Definition sched_aged_repr_fixed_with_types_observably_nr_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (preserve_direct_calls : bool) (nr : code_id -> bool)
    (age_of : static_env -> Code_age_relation.t),
    schedule_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    FlambdaReaperCallingConventions.check_cc_closed (traverse_unit flag u e)
      T cannot_change
    = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    FlambdaReaperUnboxingRefinesClosuresSpec.repr_unboxing_nr nr is_local
      (traverse_unit flag u e) T cannot_change
      (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
      to_unbox tcr e
    = true ->
    FlambdaReaperUnboxingRefinesSpec.check_unboxed_reads
      (traverse_unit flag u e) T dominated to_unbox
    = true ->
    program_defined e ->
    program_refines_observably_aged age_of e
      (rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change
         (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
         to_unbox tcr preserve_direct_calls e).

Definition sched_aged_repr_fixed_with_types_local_nr_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (preserve_direct_calls : bool) (nr : code_id -> bool)
    (age_of : static_env -> Code_age_relation.t),
    schedule_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    FlambdaReaperCallingConventions.check_cc_closed (traverse_unit flag u e)
      T cannot_change
    = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    FlambdaReaperUnboxingRefinesClosuresSpec.repr_unboxing_nr nr is_local
      (traverse_unit flag u e) T cannot_change
      (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
      to_unbox tcr e
    = true ->
    FlambdaReaperUnboxingRefinesSpec.check_unboxed_reads
      (traverse_unit flag u e) T dominated to_unbox
    = true ->
    program_defined e ->
    program_refines_observably_aged age_of e
      (rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change
         (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
         to_unbox tcr preserve_direct_calls e).

Definition sched_aged_unbox_nr_ind_with_types_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool)
    (age_of : static_env -> Code_age_relation.t),
    schedule_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    FlambdaReaperCallingConventions.check_cc_closed (traverse_unit flag u e)
      T cannot_change
    = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild_with_types flag is_local u e T cannot_change
         preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (first_rebuild_with_types flag is_local u e T cannot_change
            preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (first_rebuild_with_types flag is_local u e T cannot_change
            preserve_direct_calls))
      T1
    = true ->
    FlambdaReaperUnboxingRefinesNeverSpec.calls_unboxing_never_nr nr
      (traverse_unit flag u e) T cannot_change
      (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
      to_unbox
      (traverse_unit flag u
         (first_rebuild_with_types flag is_local u e T cannot_change
            preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperUnboxingRefinesSpec.check_unboxed_reads
      (traverse_unit flag u e) T dominated to_unbox
    = true ->
    program_defined e ->
    program_refines_observably_aged age_of e
      (rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change
         (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
         to_unbox [] preserve_direct_calls e).

Definition sched_aged_unbox_nr_ind_with_types_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool)
    (age_of : static_env -> Code_age_relation.t),
    schedule_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    FlambdaReaperCallingConventions.check_cc_closed (traverse_unit flag u e)
      T cannot_change
    = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild_with_types flag is_local u e T cannot_change
         preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (first_rebuild_with_types flag is_local u e T cannot_change
            preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (first_rebuild_with_types flag is_local u e T cannot_change
            preserve_direct_calls))
      T1
    = true ->
    FlambdaReaperUnboxingRefinesNeverSpec.calls_unboxing_never_nr nr
      (traverse_unit flag u e) T cannot_change
      (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
      to_unbox
      (traverse_unit flag u
         (first_rebuild_with_types flag is_local u e T cannot_change
            preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperUnboxingRefinesSpec.check_unboxed_reads
      (traverse_unit flag u e) T dominated to_unbox
    = true ->
    program_defined e ->
    program_refines_observably_aged age_of e
      (rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change
         (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
         to_unbox [] preserve_direct_calls e).

Definition sched_aged_unbox_unit_never_with_types_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (age_of : static_env -> Code_age_relation.t),
    schedule_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    FlambdaReaperCallingConventions.check_cc_closed (traverse_unit flag u e)
      T cannot_change
    = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild_with_types flag is_local u e T cannot_change
         preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (first_rebuild_with_types flag is_local u e T cannot_change
            preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (first_rebuild_with_types flag is_local u e T cannot_change
            preserve_direct_calls))
      T1
    = true ->
    FlambdaReaperUnboxingRefinesUnitFlowSpec.calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns
         (solution_of_tables T)
         (FlambdaReaperCallingConventions.unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change
      (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
      to_unbox e
    = true ->
    FlambdaReaperUnboxingRefinesUnitFlowSpec.used_reach_covered
      (traverse_unit flag u e) T
      (traverse_unit flag u
         (first_rebuild_with_types flag is_local u e T cannot_change
            preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperUnboxingRefinesSpec.check_unboxed_reads
      (traverse_unit flag u e) T dominated to_unbox
    = true ->
    program_defined e ->
    program_refines_observably_aged age_of e
      (rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change
         (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
         to_unbox [] preserve_direct_calls e).

Definition sched_aged_unbox_unit_never_with_types_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (age_of : static_env -> Code_age_relation.t),
    schedule_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    FlambdaReaperCallingConventions.check_cc_closed (traverse_unit flag u e)
      T cannot_change
    = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild_with_types flag is_local u e T cannot_change
         preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (first_rebuild_with_types flag is_local u e T cannot_change
            preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (first_rebuild_with_types flag is_local u e T cannot_change
            preserve_direct_calls))
      T1
    = true ->
    FlambdaReaperUnboxingRefinesUnitFlowSpec.calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns
         (solution_of_tables T)
         (FlambdaReaperCallingConventions.unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change
      (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
      to_unbox e
    = true ->
    FlambdaReaperUnboxingRefinesUnitFlowSpec.used_reach_covered
      (traverse_unit flag u e) T
      (traverse_unit flag u
         (first_rebuild_with_types flag is_local u e T cannot_change
            preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperUnboxingRefinesSpec.check_unboxed_reads
      (traverse_unit flag u e) T dominated to_unbox
    = true ->
    program_defined e ->
    program_refines_observably_aged age_of e
      (rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change
         (FlambdaReaperCallingConventions.unit_code_deps flag u e) dominated
         to_unbox [] preserve_direct_calls e).
