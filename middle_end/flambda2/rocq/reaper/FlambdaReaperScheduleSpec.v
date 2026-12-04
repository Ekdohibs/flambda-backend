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

(* The tables of the compiler's schedule, and the statements of the
   rebuild for them, which cover the units on which the rules have no
   least solution (FlambdaReaperNoLeastSpec.v).

   This file is to be reviewed: [concludes] against the rules of
   middle_end/flambda2/reaper/points_to_analysis.ml and their priority
   ([let$] or [let$$]), and against FlambdaReaperLeastSpec.derivable, of
   which it has the constructors, each with the premises that are
   tuples read off the stage in place of derived; [next_stage],
   [reached], [schedule_solution], [saturation] and [schedule_run]; and
   the statements. The proofs are FlambdaReaperScheduleProofs.v.

   The compiler's schedule. [make_schedule] groups the rules by
   priority, the rules [let$] (priority 0) and the rules [let$$]
   (priority 1), and runs [Schedule.fixpoint] of two saturations: the
   rules [let$] until nothing is added, then the rules [let$$] until
   nothing is added, and again, until a round adds nothing. The input
   relations are in the database from the start, and the
   post-processing ([field_of_constructor_is_used]) runs on the tables
   at the end. Only the rules [let$$] have guards (the rules of
   [nontop_usages] and [nontop_sources], which read [~~(any_usage x)]
   and [~~(any_source x)]), and only rules [let$] conclude [any_usage]
   and [any_source]: during a saturation of the rules [let$$] the guards
   are those of its start, a saturation of rules with fixed guards ends
   with the same tuples whatever the order of the rules, and so does
   one of the rules [let$], which have none. A saturation is then a
   sequence of steps, each of which adds every conclusion of its rules
   at the tuples so far, with the guards read off them.

   The model. [concludes is_local G first second S a]: one rule of the
   rules [let$] (if [first]) or of the rules [let$$] (if [second])
   concludes [a] from the tuples of [S], the guards read off [S]. The
   input rules ([alias], [any_usage] and [any_source] of the facts) and
   the post-processing conclude in every step. [next_stage first second
   U U']: [U'] holds the tuples of [U] and every conclusion of the
   selected rules on [U], and nothing else. [reached T]: [T] is reached
   from the tables with no tuple by such steps, each of either priority
   or of both; [schedule_solution T]: [T] is reached and closed under
   the rules ([check_closed]). The tables where the compiler's schedule
   stops are such: each saturation is a sequence of steps of its
   priority, and a round that adds nothing leaves tables closed under
   the rules of both priorities with their own guards. [schedule_run]
   models the compiler's run, its rounds of the two saturations until
   one adds nothing, and the tables where it stops are a solution of the
   schedule ([make_schedule_solution_statement]). So are the
   tables of FlambdaReaperLeast.inflate, which steps with the rules of
   both priorities, when they are closed ([inflate_schedule_statement]).
   The tuples of a stage are among those that the rules derive with no
   guard false ([schedule_derivable_statement]).

   The model differs from the compiler in that the inputs and
   [field_of_constructor_is_used] are derived along the way, with no
   guard and from tuples that the tables keep, which leaves the same
   tuples where the schedule stops; and in that the steps may be of
   either priority in any order, which covers the compiler's order and
   others. A guard that a step reads may turn false later, the
   conclusion staying: such tables may have [usages x _] with
   [any_usage x], which no least solution has
   (FlambdaReaperLeastSpec.least_no_stale_statement).

   What such tables give of the checks that the statements of the
   rebuild ask of the solution besides [check_closed]:
   - [check_field_used_exact]: every one passes it
     ([schedule_field_used_exact_statement]): each tuple of
     [field_of_constructor_is_used] is concluded at a stage, from tuples
     that the tables keep, by a rule with no guard.
   - [check_apply_widgets]: every one passes it where the nodes that
     calls read off a closure with the field of known arity get a source
     from that read only, or from an alias that holds where the closure
     has any source ([schedule_apply_widgets_statement]), as for a least
     solution, which the traversal with [Auto] gives
     (FlambdaReaperLeastSpec.traverse_widgets_read_only_statement). Two
     such nodes [a] and [a'] read off [n] have, at each stage, the same
     [any_source] and [sources], and an alias of [a] is one of [a'] or
     [a'] has any source: a step that concludes one of these of [a]
     reads the same tuples and the same guards as for [a'], and
     concludes it of [a'] too.
   - [check_unboxed_reads]: every one passes it where each read of a
     node that an allocation to unbox dominates is of a field that is
     not local, into a node that gets a source from that read only
     ([schedule_unboxed_reads_statement]), which a unit that binds each
     variable once gives (FlambdaReaperLeastSpec.
     bound_once_reads_read_only_statement); the proof of the least
     solution reads the rules that concluded each tuple, and not their
     guards.
   The statements of the rebuild for such tables
   ([schedule_rebuild_refines_observably_statement],
   [schedule_rebuild_cc_refines_observably_statement],
   [schedule_rebuild_unbox_refines_observably_statement],
   [schedule_rebuild_cc_auto_refines_observably_statement],
   [schedule_rebuild_unbox_bound_once_observably_statement]) are
   those of FlambdaReaperLeastSpec.v for the least solution, with the
   tables of the schedule in its place. Nothing is found false.

   The examples, the units of FlambdaReaperNoLeastSpec.v on which the
   rules have no least solution with the tables of [inflate], are in
   FlambdaReaperScheduleExamplesSpec.v. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperFlowSpec FlambdaReaperRebuild
  FlambdaReaperRebuildSpec FlambdaReaperCallingConventions
  FlambdaReaperCallingConventionsSpec FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperLeast
  FlambdaReaperLeastSpec.
Import ListNotations.

(* ======================================================================== *)
(* A step of the schedule                                                   *)
(* ======================================================================== *)

Section Conclusion.

Variable is_local : field -> bool.
Variable G : graph.
(* Whether the rules [let$] and the rules [let$$] apply. *)
Variable first second : bool.
(* The tuples so far, which the premises and the guards read. *)
Variable S : solution.

(* What one rule concludes from the tuples of [S], a constructor for each
   of FlambdaReaperLeastSpec.derivable, in its order, with the priority
   of the rule of points_to_analysis.ml that it is. *)
Inductive concludes : atom -> Prop :=
  (* alias_rules *)
  | cn_alias_input : ∀ to_ from,
      g_alias G to_ from -> concludes (Atom_alias to_ from)
  | cn_alias_propagate : ∀ if_used to_ from,
      first = true ->
      s_any_usage S if_used = true -> g_propagate G if_used to_ from ->
      concludes (Atom_alias to_ from)
  | cn_alias_if_any_source : ∀ if_any_source to_ from,
      first = true ->
      s_any_source S if_any_source = true ->
      g_alias_if_any_source G if_any_source to_ from ->
      concludes (Atom_alias to_ from)
  | cn_alias_constructor_usage : ∀ base base_use relation to_ from,
      second = true ->
      g_constructor G base relation from ->
      s_usages S base base_use = true -> s_any_usage S base = false ->
      g_accessor G to_ relation base_use ->
      concludes (Atom_alias to_ from)
  | cn_alias_local_constructor_usage : ∀ base base_use relation to_ from,
      second = true ->
      is_local relation = true ->
      g_constructor G base relation from ->
      s_usages S base base_use = true ->
      g_accessor G to_ relation base_use ->
      concludes (Atom_alias to_ from)
  | cn_alias_parameter_usage : ∀ base base_use relation to_ from,
      second = true ->
      g_parameter G base relation to_ ->
      s_usages S base base_use = true -> s_any_usage S base = false ->
      g_argument G from relation base_use ->
      concludes (Atom_alias to_ from)
  | cn_alias_accessor_source : ∀ base base_source relation to_ from,
      second = true ->
      g_accessor G to_ relation base ->
      s_sources S base base_source = true -> s_any_source S base = false ->
      g_constructor G base_source relation from ->
      concludes (Atom_alias to_ from)
  | cn_alias_local_accessor_source : ∀ base base_source relation to_ from,
      second = true ->
      is_local relation = true ->
      g_accessor G to_ relation base ->
      s_sources S base base_source = true ->
      g_constructor G base_source relation from ->
      concludes (Atom_alias to_ from)
  | cn_alias_escaping_reading : ∀ relation to_ from,
      first = true ->
      s_escaping_field S relation from = true ->
      s_reading_field S relation to_ = true ->
      concludes (Atom_alias to_ from)
  | cn_alias_argument_source : ∀ base base_source relation to_ from,
      second = true ->
      g_argument G from relation base ->
      s_sources S base base_source = true -> s_any_source S base = false ->
      g_parameter G base_source relation to_ ->
      concludes (Atom_alias to_ from)
  (* has_usage_rules *)
  | cn_has_usage_any : ∀ x,
      first = true ->
      s_any_usage S x = true -> concludes (Atom_has_usage x)
  | cn_has_usage_alias : ∀ to_ from,
      first = true ->
      s_has_usage S to_ = true -> s_alias S to_ from = true ->
      concludes (Atom_has_usage from)
  | cn_has_usage_accessor : ∀ to_ relation base,
      second = true ->
      s_has_usage S to_ = true -> g_accessor G to_ relation base ->
      concludes (Atom_has_usage base)
  | cn_has_usage_argument : ∀ from relation base,
      second = true ->
      s_has_source S from = true -> g_argument G from relation base ->
      concludes (Atom_has_usage base)
  (* has_source_rules *)
  | cn_has_source_any : ∀ x,
      first = true ->
      s_any_source S x = true -> concludes (Atom_has_source x)
  | cn_has_source_alias : ∀ from to_,
      first = true ->
      s_has_source S from = true -> s_alias S to_ from = true ->
      concludes (Atom_has_source to_)
  | cn_has_source_constructor : ∀ from relation base,
      second = true ->
      s_has_source S from = true -> g_constructor G base relation from ->
      concludes (Atom_has_source base)
  | cn_has_source_function_slot : ∀ from relation base,
      second = true ->
      g_constructor G base relation from -> is_function_slot relation = true ->
      concludes (Atom_has_source base)
  | cn_has_source_parameter : ∀ to_ relation base,
      second = true ->
      s_has_usage S to_ = true -> g_parameter G base relation to_ ->
      concludes (Atom_has_source base)
  (* any_usage_rules *)
  | cn_any_usage_use : ∀ to_ from,
      first = true ->
      s_has_usage S to_ = true -> g_use G to_ from ->
      concludes (Atom_any_usage from)
  | cn_any_usage_alias : ∀ to_ from,
      first = true ->
      s_any_usage S to_ = true -> s_alias S to_ from = true ->
      concludes (Atom_any_usage from)
  | cn_any_usage_constructor : ∀ base relation from,
      first = true ->
      s_any_usage S base = true -> g_constructor G base relation from ->
      is_local relation = false -> concludes (Atom_any_usage from)
  | cn_any_usage_argument : ∀ base relation from,
      first = true ->
      s_any_source S base = true -> g_argument G from relation base ->
      concludes (Atom_any_usage from)
  (* any_source_rules *)
  | cn_any_source_input : ∀ x,
      g_any_source G x -> concludes (Atom_any_source x)
  | cn_any_source_zero_alloc : ∀ x,
      first = true ->
      g_zero_alloc_source G x -> concludes (Atom_any_source x)
  | cn_any_source_if_used : ∀ if_used x,
      first = true ->
      s_any_usage S if_used = true -> g_any_source_if_used G if_used x ->
      concludes (Atom_any_source x)
  | cn_any_source_alias : ∀ from to_,
      first = true ->
      s_alias S to_ from = true -> s_any_source S from = true ->
      concludes (Atom_any_source to_)
  | cn_any_source_parameter : ∀ base relation to_,
      first = true ->
      s_any_usage S base = true -> g_parameter G base relation to_ ->
      concludes (Atom_any_source to_)
  | cn_any_source_accessor : ∀ base relation to_,
      first = true ->
      s_any_source S base = true -> g_accessor G to_ relation base ->
      is_local relation = false -> concludes (Atom_any_source to_)
  | cn_any_source_use : ∀ from to_,
      first = true ->
      s_has_source S from = true -> g_use G to_ from ->
      concludes (Atom_any_source to_)
  (* The input [any_usage]. *)
  | cn_any_usage_input : ∀ x,
      g_any_usage G x -> concludes (Atom_any_usage x)
  (* usages_rules, with the guard of [nontop_usages] *)
  | cn_usages_accessor : ∀ to_ relation base,
      second = true ->
      g_accessor G to_ relation base -> s_any_usage S base = false ->
      concludes (Atom_usages base base)
  | cn_usages_argument : ∀ from relation base,
      second = true ->
      g_argument G from relation base -> s_any_usage S base = false ->
      concludes (Atom_usages base base)
  | cn_usages_alias : ∀ to_ from usage,
      second = true ->
      s_usages S to_ usage = true -> s_any_usage S to_ = false ->
      s_alias S to_ from = true -> s_any_usage S from = false ->
      concludes (Atom_usages from usage)
  (* sources_rules, with the guard of [nontop_sources] *)
  | cn_sources_constructor : ∀ from relation base,
      second = true ->
      g_constructor G base relation from -> s_any_source S base = false ->
      concludes (Atom_sources base base)
  | cn_sources_parameter : ∀ to_ relation base,
      second = true ->
      g_parameter G base relation to_ -> s_any_source S base = false ->
      concludes (Atom_sources base base)
  | cn_sources_alias : ∀ from to_ source,
      second = true ->
      s_sources S from source = true -> s_any_source S from = false ->
      s_alias S to_ from = true -> s_any_source S to_ = false ->
      concludes (Atom_sources to_ source)
  (* local_rules *)
  | cn_escaping_field_rule : ∀ base relation from,
      first = true ->
      s_any_usage S base = true -> g_constructor G base relation from ->
      is_local relation = true ->
      concludes (Atom_escaping_field relation from)
  | cn_reading_field_rule : ∀ base relation to_,
      first = true ->
      s_any_source S base = true -> g_accessor G to_ relation base ->
      is_local relation = true ->
      concludes (Atom_reading_field relation to_)
  (* post_processing_rules: [field_of_constructor_is_used] *)
  | cn_field_used_any_usage : ∀ base relation from,
      g_constructor G base relation from ->
      s_any_usage S base = true -> is_local relation = false ->
      concludes (Atom_field_used base relation)
  | cn_field_used_usage : ∀ base relation from usage v,
      g_constructor G base relation from ->
      s_usages S base usage = true -> g_accessor G v relation usage ->
      s_has_usage S v = true ->
      concludes (Atom_field_used base relation)
  | cn_field_used_reading : ∀ base relation from x,
      g_constructor G base relation from ->
      s_any_usage S base = true ->
      s_reading_field S relation x = true ->
      s_has_usage S x = true ->
      concludes (Atom_field_used base relation)
  | cn_field_used_local_source : ∀ usage base relation from v,
      g_constructor G base relation from ->
      s_sources S usage base = true -> is_local relation = true ->
      s_any_usage S base = true -> g_accessor G v relation usage ->
      s_has_usage S v = true ->
      concludes (Atom_field_used base relation).

End Conclusion.

(* [U'] is [U] with every conclusion of the rules [let$] (if [first])
   and [let$$] (if [second]) on [U], the guards read off [U], and
   nothing else. *)
Definition next_stage (is_local : field -> bool) (F : facts)
    (first second : bool) (U U' : tables) : Prop :=
  ∀ a : atom,
    holds (solution_of_tables U') a = true
    <-> holds (solution_of_tables U) a = true
        ∨ concludes is_local (graph_of_facts F) first second
            (solution_of_tables U) a.

(* The stages of the schedule: from the tables with no tuple, steps of
   the rules of either priority or of both. *)
Inductive reached (is_local : field -> bool) (F : facts) : tables -> Prop :=
  | reached_empty : reached is_local F empty_tables
  | reached_next : ∀ (first second : bool) (U U' : tables),
      reached is_local F U -> next_stage is_local F first second U U' ->
      reached is_local F U'.

(* The tables where the schedule stops: reached, and closed under the
   rules. *)
Definition schedule_solution (is_local : field -> bool) (F : facts)
    (T : tables) : Prop :=
  reached is_local F T ∧ check_closed is_local F T = true.

(* A saturation of the rules of the selected priorities from [U]: steps
   until one adds nothing; [U'] is where it stops. *)
Inductive saturation (is_local : field -> bool) (F : facts)
    (first second : bool) : tables -> tables -> Prop :=
  | saturation_done : ∀ U : tables,
      next_stage is_local F first second U U ->
      saturation is_local F first second U U
  | saturation_step : ∀ U U' U'' : tables,
      next_stage is_local F first second U U' ->
      saturation is_local F first second U' U'' ->
      saturation is_local F first second U U''.

(* The compiler's schedule ([Schedule.fixpoint] of the two saturations
   of [make_schedule]): rounds of a saturation of the rules [let$] then
   of the rules [let$$], until a round adds nothing, that is a step of
   either adds nothing. *)
Inductive schedule_run (is_local : field -> bool) (F : facts)
    : tables -> tables -> Prop :=
  | run_stop : ∀ U : tables,
      next_stage is_local F true false U U ->
      next_stage is_local F false true U U ->
      schedule_run is_local F U U
  | run_round : ∀ U U1 U2 U' : tables,
      saturation is_local F true false U U1 ->
      saturation is_local F false true U1 U2 ->
      schedule_run is_local F U2 U' ->
      schedule_run is_local F U U'.

(* The tables where the run of the schedule from the tables with no
   tuple stops are a solution of the schedule. *)
Definition make_schedule_solution_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables),
    schedule_run is_local F empty_tables T ->
    schedule_solution is_local F T.

(* The tables of FlambdaReaperLeast.inflate, which steps with the rules
   of both priorities, the guards read off the tables so far, are a
   solution of the schedule when they are closed. *)
Definition inflate_schedule_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (fuel : nat),
    check_closed is_local F (inflate is_local F fuel empty_tables) = true ->
    schedule_solution is_local F (inflate is_local F fuel empty_tables).

(* Every tuple of a stage is derived by the rules with no guard false
   (the guards read off the tables with no tuple): the tables of the
   schedule are within what the rules derive whatever the guards. *)
Definition schedule_derivable_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables) (a : atom),
    reached is_local F T ->
    holds (solution_of_tables T) a = true ->
    derivable is_local (graph_of_facts F) (solution_of_tables empty_tables)
      a.

(* ======================================================================== *)
(* The checks                                                               *)
(* ======================================================================== *)

Definition schedule_field_used_exact_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables),
    schedule_solution is_local F T ->
    check_field_used_exact is_local F T = true.

Definition schedule_apply_widgets_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables),
    is_local_slots_only is_local ->
    schedule_solution is_local F T ->
    check_widgets_read_only F = true ->
    check_apply_widgets F T = true.

Definition schedule_unboxed_reads_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (cannot_change : list node) (max_unbox_size : nat)
    (lambda_lifting : bool),
    schedule_solution is_local F T ->
    check_reads_read_only is_local F (derive_dominated T)
      (derive_to_unbox is_local F T cannot_change max_unbox_size
         lambda_lifting)
    = true ->
    check_unboxed_reads F T (derive_dominated T)
      (derive_to_unbox is_local F T cannot_change max_unbox_size
         lambda_lifting)
    = true.

(* ======================================================================== *)
(* The statements of the rebuild for the tables of the schedule             *)
(* ======================================================================== *)

Definition schedule_rebuild_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    program_refines_observably e
      (rebuild_unit_from_tables (traverse_unit flag u e) T
         preserve_direct_calls e).

Definition schedule_rebuild_cc_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    check_widgets_read_only (traverse_unit flag u e) = true ->
    program_refines_observably e
      (rebuild_unit_cc_from_tables (traverse_unit flag u e) T
         (derive_cannot_change (traverse_unit flag u e) T)
         (unit_code_deps flag u e) preserve_direct_calls e).

Definition schedule_rebuild_unbox_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (max_unbox_size : nat)
    (lambda_lifting preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    static_constants (unit_codes e) e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    schedule_solution is_local (traverse_unit flag u e) T ->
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

(* With [Auto], the statement of the rebuild with changes of calling
   convention for the tables of the schedule, without the check of the
   graph, which the traversal passes. *)
Definition schedule_rebuild_cc_auto_refines_observably_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    program_refines_observably e
      (rebuild_unit_cc_from_tables (traverse_unit Auto u e) T
         (derive_cannot_change (traverse_unit Auto u e) T)
         (unit_code_deps Auto u e) preserve_direct_calls e).

(* For a unit that binds each variable once, the statement of the
   rebuild with unboxing for the tables of the schedule, without the
   check of the graph. *)
Definition schedule_rebuild_unbox_bound_once_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (max_unbox_size : nat)
    (lambda_lifting preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    static_constants (unit_codes e) e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit flag u e) T ->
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
