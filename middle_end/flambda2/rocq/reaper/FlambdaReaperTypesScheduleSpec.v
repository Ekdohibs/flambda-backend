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

(* The statements of the rewriting of types for the tables of the
   compiler's schedule (FlambdaReaperScheduleSpec.schedule_solution),
   which cover the units on which the rules have no least solution
   (FlambdaReaperNoLeastSpec.v).

   This file is to be reviewed: the statements, against those of
   FlambdaReaperTypesSpec.v and FlambdaReaperTypesTermSpec.v of the same
   names without [schedule_], of which they are copies with
   [schedule_solution] in place of [least_solution]. The proofs are
   FlambdaReaperTypesScheduleProofs.v, which needs no review.

   What the proofs of the rewriting read of a least solution
   (FlambdaReaperTypesSpec.v, its section on the solution): that it is
   closed, that each usage of a node that has not any source has the
   sources of the node ([usages_carry_sources] in the proofs), that a
   node with a source has any source or a source with a source
   ([has_source_sources]), and, where they read the metadata of a value
   slot off the tables, that no tuple is stale
   (FlambdaReaperLeastSpec.least_no_stale_statement). The tables of the
   schedule may have stale tuples: a guard that a rule read may turn
   false later, its conclusion staying. Each of the four uses of no stale
   tuple applies a rule of [closed] guarded on the absence of [any_usage]
   or [any_source]; where the guard fails, the conclusion comes from a
   rule with no guard: [any_source_alias] for the sources carried along
   an alias (a source of a node with any source, aliased into a node
   without, would give the latter any source), and, for a field of an
   allocation with any usage that is not local, [any_usage_constructor]
   (what the allocation holds there has any usage) or the test of
   [field_of_constructor_is_used_top] that the allocation has any usage
   (which [field_used_as] reads only where that test fails). The two
   facts of the derivations hold of the tables of the schedule by an
   induction on its stages (FlambdaReaperScheduleProofs.sched_usages_flow
   and [sched_has_source_allocation]). So the metadata of a value slot
   of a set, read off the tables of the schedule, holds where the slot
   is held ([schedule_follow_field_at_statement]), and there is one
   where what is held there has a source
   ([schedule_follow_field_some_statement]).

   The statements of the rewriting: [schedule_rewrite_type_sound_statement],
   [schedule_rewrite_symbol_type_sound_statement],
   [schedule_rewrite_result_type_sound_statement] and their forms for
   the types whose closure types need not be aliases ([_unaliased_],
   whose names drop [rewrite_] with [_landed]);
   the statements of the two runs
   ([schedule_exported_types_sound_statement],
   [schedule_exported_unaliased_types_sound_statement]); and those with
   no premise on the runs, which the checks of the solution that
   [rebuild_exit_relation_holds_statement] asks give
   (FlambdaReaperScheduleSpec.schedule_field_used_exact_statement):
   [schedule_types_end_to_end_statement],
   [schedule_unaliased_types_end_to_end_statement], and their forms with
   the check of the term
   ([schedule_types_end_to_end_term_statement],
   [schedule_unaliased_types_end_to_end_term_statement]). Each with
   [_landed], for the fixes to land. The units of
   FlambdaReaperNoLeastSpec.v, with the tables of [inflate], are of
   their fragment ([schedule_types_examples_statement]). Nothing is
   found false. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaPrimitiveSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperRebuild FlambdaReaperFlowSpec
  FlambdaReaperLeastSpec FlambdaReaperLocalFields FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperTypesTermSpec
  FlambdaReaperScheduleSpec
  FlambdaReaperScheduleExamplesSpec.
From OxCamlFlambda2 Require FlambdaReaperRebuildSpec FlambdaReaperUnboxing
  FlambdaReaperLeast.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeMeaningSpec FlambdaBindingTime FlambdaTypingEnv
  FlambdaTypingEnvSpec.
Import ListNotations.

(* ======================================================================== *)
(* The metadata of a value slot                                             *)
(* ======================================================================== *)

(* The metadata that [follow_field_for_set_of_closures] reads off the
   tables of the schedule for the value slot [w] of a set whose closures
   all hold [from] there holds where [from] is. *)
Definition schedule_follow_field_at_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (nodes : list (function_slot * node))
    (w : value_slot) (from : node) (m : rewrite_metadata),
    schedule_solution is_local F T ->
    (∀ (g : function_slot) (c : node),
       (g, c) ∈ nodes ->
       ∀ b : node,
         g_constructor (graph_of_facts F) c (Field_value_slot w) b
         <-> b = from) ->
    follow_field_for_set_of_closures (plain_context is_local F T sets) nodes
      w
    = Some m ->
    metadata_at (solution_of_tables T) m from.

(* It has an answer where [from] has a source. *)
Definition schedule_follow_field_some_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (nodes : list (function_slot * node))
    (w : value_slot) (from : node),
    schedule_solution is_local F T ->
    (∀ (g : function_slot) (c : node),
       (g, c) ∈ nodes ->
       ∀ b : node,
         g_constructor (graph_of_facts F) c (Field_value_slot w) b
         <-> b = from) ->
    s_has_source (solution_of_tables T) from = true ->
    follow_field_for_set_of_closures (plain_context is_local F T sets) nodes
      w
    <> None.

(* ======================================================================== *)
(* The rewriting                                                            *)
(* ======================================================================== *)

(* FlambdaReaperTypesSpec.rewrite_type_sound_with. *)
Definition schedule_rewrite_type_sound_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (v v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    copies_valued tenv canon valuation valuation' ->
    type_in_fragment valuation t ->
    rebuilt_under (graph_of_facts F) (solution_of_tables T) m v v' ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary fx (plain_context is_local F T sets) tenv canon fuel
         m t).

Definition schedule_rewrite_type_sound_statement : Prop :=
  schedule_rewrite_type_sound_with all_fixes.

Definition schedule_rewrite_type_sound_landed_statement : Prop :=
  schedule_rewrite_type_sound_with landed_fixes.

(* FlambdaReaperTypesSpec.rewrite_symbol_type_sound_with. *)
Definition schedule_rewrite_symbol_type_sound_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (s : symbol) (allocated : statically_allocated_value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    copies_valued tenv canon valuation valuation' ->
    lookup s (static_values statics) = Some allocated ->
    type_satisfied statics' valuation' (Value_symbol s)
      (rewrite_symbol_type fx (plain_context is_local F T sets) tenv canon s).

Definition schedule_rewrite_symbol_type_sound_statement : Prop :=
  schedule_rewrite_symbol_type_sound_with all_fixes.

Definition schedule_rewrite_symbol_type_sound_landed_statement : Prop :=
  schedule_rewrite_symbol_type_sound_with landed_fixes.

(* FlambdaReaperTypesSpec.rewrite_unaliased_type_sound_with. *)
Definition schedule_rewrite_unaliased_type_sound_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (v v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    static_sets_whole (solution_of_tables T) statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    type_in_fragment_with true valuation t ->
    rebuilt_under (graph_of_facts F) (solution_of_tables T) m v v' ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary fx (plain_context is_local F T sets) tenv
         canon fuel m t).

Definition schedule_rewrite_unaliased_type_sound_statement : Prop :=
  schedule_rewrite_unaliased_type_sound_with all_fixes.

Definition schedule_rewrite_unaliased_type_sound_landed_statement : Prop :=
  schedule_rewrite_unaliased_type_sound_with landed_fixes.

(* FlambdaReaperTypesSpec.rewrite_unaliased_symbol_type_sound_with. *)
Definition schedule_rewrite_unaliased_symbol_type_sound_with (fx : fixes)
    : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (s : symbol) (allocated : statically_allocated_value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    static_sets_whole (solution_of_tables T) statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    lookup s (static_values statics) = Some allocated ->
    type_satisfied statics' valuation' (Value_symbol s)
      (rewrite_symbol_type fx (plain_context is_local F T sets) tenv
         canon s).

Definition schedule_rewrite_unaliased_symbol_type_sound_statement : Prop :=
  schedule_rewrite_unaliased_symbol_type_sound_with all_fixes.

Definition schedule_unaliased_symbol_type_sound_landed_statement : Prop :=
  schedule_rewrite_unaliased_symbol_type_sound_with landed_fixes.

(* FlambdaReaperTypesSpec.rewrite_result_type_sound_with. *)
Definition schedule_rewrite_result_type_sound_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (code_var type_var : variable) (v v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    copies_valued tenv canon valuation valuation' ->
    Typing_env.find tenv (Name_var type_var) None <> None ->
    lookup type_var valuation = Some v ->
    rebuilt_value (graph_of_facts F) (solution_of_tables T) v
      (Node_variable code_var) v' ->
    type_satisfied statics' valuation' v'
      (rewrite_result_type fx (plain_context is_local F T sets) tenv canon
         code_var type_var).

Definition schedule_rewrite_result_type_sound_statement : Prop :=
  schedule_rewrite_result_type_sound_with all_fixes.

Definition schedule_rewrite_result_type_sound_landed_statement : Prop :=
  schedule_rewrite_result_type_sound_with landed_fixes.

(* FlambdaReaperTypesSpec.rewrite_unaliased_result_type_sound_with. *)
Definition schedule_rewrite_unaliased_result_type_sound_with (fx : fixes)
    : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (code_var type_var : variable) (v v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    static_sets_whole (solution_of_tables T) statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    Typing_env.find tenv (Name_var type_var) None <> None ->
    lookup type_var valuation = Some v ->
    rebuilt_value (graph_of_facts F) (solution_of_tables T) v
      (Node_variable code_var) v' ->
    type_satisfied statics' valuation' v'
      (rewrite_result_type fx (plain_context is_local F T sets) tenv
         canon code_var type_var).

Definition schedule_rewrite_unaliased_result_type_sound_statement : Prop :=
  schedule_rewrite_unaliased_result_type_sound_with all_fixes.

Definition schedule_unaliased_result_type_sound_landed_statement : Prop :=
  schedule_rewrite_unaliased_result_type_sound_with landed_fixes.

(* ======================================================================== *)
(* The two runs                                                             *)
(* ======================================================================== *)

(* FlambdaReaperTypesSpec.exported_types_sound_with. *)
Definition schedule_exported_types_sound_with (fx : fixes) : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool) (sets : list set_of_closures)
    (tenv : Typing_env.t) (canon : canon_fn) (valuation valuation' : env)
    (n : nat) (s : state) (k : continuation) (vs : list value) (hp : heap)
    (rd : read_record) (sym : symbol)
    (allocated : statically_allocated_value),
    is_local_slots_only is_local ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    sets_of_graph (graph_of_facts (traverse_unit flag u e)) sets ->
    rebuild_exit_relation (graph_of_facts (traverse_unit flag u e))
      (solution_of_tables T) e
      (rebuild_unit_from_tables (traverse_unit flag u e) T
         preserve_direct_calls e) ->
    run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
    step s = Exit k vs hp rd ->
    typing_env_satisfied_strictly (state_statics s) valuation tenv ->
    env_in_fragment valuation tenv ->
    copies_valued tenv canon valuation valuation' ->
    lookup sym (static_values (state_statics s)) = Some allocated ->
    ∃ (m : nat) (t : state) (vs' : list value) (rd' : read_record),
      run m
        (State
           (rebuild_unit_from_tables (traverse_unit flag u e) T
              preserve_direct_calls e)
           [] [] empty_static_env empty_heap no_reads)
      = Step t
      ∧ step t = Exit k vs' hp rd'
      ∧ type_satisfied (state_statics t) valuation' (Value_symbol sym)
          (rewrite_symbol_type fx
             (plain_context is_local (traverse_unit flag u e) T sets) tenv
             canon sym).

Definition schedule_exported_types_sound_statement : Prop :=
  schedule_exported_types_sound_with all_fixes.

Definition schedule_exported_types_sound_landed_statement : Prop :=
  schedule_exported_types_sound_with landed_fixes.

(* FlambdaReaperTypesSpec.exported_unaliased_types_sound_with. *)
Definition schedule_exported_unaliased_types_sound_with (fx : fixes)
    : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool) (sets : list set_of_closures)
    (tenv : Typing_env.t) (canon : canon_fn) (valuation valuation' : env)
    (n : nat) (s : state) (k : continuation) (vs : list value) (hp : heap)
    (rd : read_record) (sym : symbol)
    (allocated : statically_allocated_value),
    is_local_slots_only is_local ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    sets_of_graph (graph_of_facts (traverse_unit flag u e)) sets ->
    rebuild_exit_relation_whole (graph_of_facts (traverse_unit flag u e))
      (solution_of_tables T) e
      (rebuild_unit_from_tables (traverse_unit flag u e) T
         preserve_direct_calls e) ->
    run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
    step s = Exit k vs hp rd ->
    typing_env_satisfied_strictly (state_statics s) valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    copies_valued tenv canon valuation valuation' ->
    lookup sym (static_values (state_statics s)) = Some allocated ->
    ∃ (m : nat) (t : state) (vs' : list value) (rd' : read_record),
      run m
        (State
           (rebuild_unit_from_tables (traverse_unit flag u e) T
              preserve_direct_calls e)
           [] [] empty_static_env empty_heap no_reads)
      = Step t
      ∧ step t = Exit k vs' hp rd'
      ∧ type_satisfied (state_statics t) valuation' (Value_symbol sym)
          (rewrite_symbol_type fx
             (plain_context is_local (traverse_unit flag u e) T sets) tenv
             canon sym).

Definition schedule_exported_unaliased_types_sound_statement : Prop :=
  schedule_exported_unaliased_types_sound_with all_fixes.

Definition schedule_exported_unaliased_types_sound_landed_statement : Prop :=
  schedule_exported_unaliased_types_sound_with landed_fixes.

(* FlambdaReaperTypesSpec.exported_types_sound_end_to_end_with: no
   premise on the runs but [exits_of_values]. *)
Definition schedule_exported_types_sound_end_to_end_with (fx : fixes)
    : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool) (sets : list set_of_closures)
    (tenv : Typing_env.t) (canon : canon_fn) (valuation valuation' : env)
    (n : nat) (s : state) (k : continuation) (vs : list value) (hp : heap)
    (rd : read_record) (sym : symbol)
    (allocated : statically_allocated_value),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    variables_bound_once e = true ->
    exits_of_values e ->
    sets_of_graph (graph_of_facts (traverse_unit flag u e)) sets ->
    run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
    step s = Exit k vs hp rd ->
    typing_env_satisfied_strictly (state_statics s) valuation tenv ->
    env_in_fragment valuation tenv ->
    copies_valued tenv canon valuation valuation' ->
    lookup sym (static_values (state_statics s)) = Some allocated ->
    ∃ (m : nat) (t : state) (vs' : list value) (rd' : read_record),
      run m
        (State
           (rebuild_unit_from_tables (traverse_unit flag u e) T
              preserve_direct_calls e)
           [] [] empty_static_env empty_heap no_reads)
      = Step t
      ∧ step t = Exit k vs' hp rd'
      ∧ type_satisfied (state_statics t) valuation' (Value_symbol sym)
          (rewrite_symbol_type fx
             (plain_context is_local (traverse_unit flag u e) T sets) tenv
             canon sym).

Definition schedule_types_end_to_end_statement : Prop :=
  schedule_exported_types_sound_end_to_end_with all_fixes.

Definition schedule_types_end_to_end_landed_statement : Prop :=
  schedule_exported_types_sound_end_to_end_with landed_fixes.

(* FlambdaReaperTypesSpec.exported_unaliased_types_sound_end_to_end_with. *)
Definition schedule_exported_unaliased_types_sound_end_to_end_with
    (fx : fixes) : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool) (sets : list set_of_closures)
    (tenv : Typing_env.t) (canon : canon_fn) (valuation valuation' : env)
    (n : nat) (s : state) (k : continuation) (vs : list value) (hp : heap)
    (rd : read_record) (sym : symbol)
    (allocated : statically_allocated_value),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    variables_bound_once e = true ->
    exits_of_values e ->
    sets_of_graph (graph_of_facts (traverse_unit flag u e)) sets ->
    run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
    step s = Exit k vs hp rd ->
    typing_env_satisfied_strictly (state_statics s) valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    copies_valued tenv canon valuation valuation' ->
    lookup sym (static_values (state_statics s)) = Some allocated ->
    ∃ (m : nat) (t : state) (vs' : list value) (rd' : read_record),
      run m
        (State
           (rebuild_unit_from_tables (traverse_unit flag u e) T
              preserve_direct_calls e)
           [] [] empty_static_env empty_heap no_reads)
      = Step t
      ∧ step t = Exit k vs' hp rd'
      ∧ type_satisfied (state_statics t) valuation' (Value_symbol sym)
          (rewrite_symbol_type fx
             (plain_context is_local (traverse_unit flag u e) T sets) tenv
             canon sym).

Definition schedule_unaliased_types_end_to_end_statement : Prop :=
  schedule_exported_unaliased_types_sound_end_to_end_with all_fixes.

Definition schedule_unaliased_types_end_to_end_landed_statement : Prop :=
  schedule_exported_unaliased_types_sound_end_to_end_with landed_fixes.

(* FlambdaReaperTypesTermSpec.types_end_to_end_term_with: the check of
   the term in place of [exits_of_values]. *)
Definition schedule_types_end_to_end_term_with (fx : fixes) : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool) (sets : list set_of_closures)
    (tenv : Typing_env.t) (canon : canon_fn) (valuation valuation' : env)
    (n : nat) (s : state) (k : continuation) (vs : list value) (hp : heap)
    (rd : read_record) (sym : symbol)
    (allocated : statically_allocated_value),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    variables_bound_once e = true ->
    unit_of_values e = true ->
    sets_of_graph (graph_of_facts (traverse_unit flag u e)) sets ->
    run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
    step s = Exit k vs hp rd ->
    typing_env_satisfied_strictly (state_statics s) valuation tenv ->
    env_in_fragment valuation tenv ->
    copies_valued tenv canon valuation valuation' ->
    lookup sym (static_values (state_statics s)) = Some allocated ->
    ∃ (m : nat) (t : state) (vs' : list value) (rd' : read_record),
      run m
        (State
           (rebuild_unit_from_tables (traverse_unit flag u e) T
              preserve_direct_calls e)
           [] [] empty_static_env empty_heap no_reads)
      = Step t
      ∧ step t = Exit k vs' hp rd'
      ∧ type_satisfied (state_statics t) valuation' (Value_symbol sym)
          (rewrite_symbol_type fx
             (plain_context is_local (traverse_unit flag u e) T sets) tenv
             canon sym).

Definition schedule_types_end_to_end_term_statement : Prop :=
  schedule_types_end_to_end_term_with all_fixes.

Definition schedule_types_end_to_end_term_landed_statement : Prop :=
  schedule_types_end_to_end_term_with landed_fixes.

(* FlambdaReaperTypesTermSpec.unaliased_types_end_to_end_term_with. *)
Definition schedule_unaliased_types_end_to_end_term_with (fx : fixes)
    : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool) (sets : list set_of_closures)
    (tenv : Typing_env.t) (canon : canon_fn) (valuation valuation' : env)
    (n : nat) (s : state) (k : continuation) (vs : list value) (hp : heap)
    (rd : read_record) (sym : symbol)
    (allocated : statically_allocated_value),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    variables_bound_once e = true ->
    unit_of_values e = true ->
    sets_of_graph (graph_of_facts (traverse_unit flag u e)) sets ->
    run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
    step s = Exit k vs hp rd ->
    typing_env_satisfied_strictly (state_statics s) valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    copies_valued tenv canon valuation valuation' ->
    lookup sym (static_values (state_statics s)) = Some allocated ->
    ∃ (m : nat) (t : state) (vs' : list value) (rd' : read_record),
      run m
        (State
           (rebuild_unit_from_tables (traverse_unit flag u e) T
              preserve_direct_calls e)
           [] [] empty_static_env empty_heap no_reads)
      = Step t
      ∧ step t = Exit k vs' hp rd'
      ∧ type_satisfied (state_statics t) valuation' (Value_symbol sym)
          (rewrite_symbol_type fx
             (plain_context is_local (traverse_unit flag u e) T sets) tenv
             canon sym).

Definition schedule_unaliased_types_end_to_end_term_statement : Prop :=
  schedule_unaliased_types_end_to_end_term_with all_fixes.

Definition schedule_unaliased_types_end_to_end_term_landed_statement : Prop :=
  schedule_unaliased_types_end_to_end_term_with landed_fixes.

(* ======================================================================== *)
(* The units with no least solution                                         *)
(* ======================================================================== *)

(* The units of FlambdaReaperNoLeastSpec.v (ScheduleExamples.units), with
   the tables of [inflate], which are a solution of the schedule
   (FlambdaReaperScheduleExamplesSpec.schedule_examples_statement), are
   of the fragment of [schedule_types_end_to_end_term_statement]: each
   binds each variable once and passes [unit_of_values], so that the
   types that the reaper exports for its symbols, rewritten with the
   tables of [inflate], hold of them where the rebuilt unit exits. *)
Definition schedule_types_examples_statement : Prop :=
  ∀ e : expr,
    e ∈ ScheduleExamples.units ->
    variables_bound_once e = true ∧ unit_of_values e = true
    ∧ ∀ (preserve_direct_calls : bool) (sets : list set_of_closures)
        (tenv : Typing_env.t) (canon : canon_fn) (valuation valuation' : env)
        (n : nat) (s : state) (k : continuation) (vs : list value)
        (hp : heap) (rd : read_record) (sym : symbol)
        (allocated : statically_allocated_value),
        let F := traverse_unit Auto FlambdaReaperUnboxing.Examples.interface
                   e in
        let T := FlambdaReaperLeast.inflate
                   FlambdaReaperUnboxing.Examples.no_local F 200
                   FlambdaReaperLeast.empty_tables in
        sets_of_graph (graph_of_facts F) sets ->
        run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
        step s = Exit k vs hp rd ->
        typing_env_satisfied_strictly (state_statics s) valuation tenv ->
        env_in_fragment valuation tenv ->
        copies_valued tenv canon valuation valuation' ->
        lookup sym (static_values (state_statics s)) = Some allocated ->
        ∃ (m : nat) (t : state) (vs' : list value) (rd' : read_record),
          run m
            (State (rebuild_unit_from_tables F T preserve_direct_calls e)
               [] [] empty_static_env empty_heap no_reads)
          = Step t
          ∧ step t = Exit k vs' hp rd'
          ∧ type_satisfied (state_statics t) valuation' (Value_symbol sym)
              (rewrite_symbol_type all_fixes
                 (plain_context FlambdaReaperUnboxing.Examples.no_local F T
                    sets)
                 tenv canon sym).
