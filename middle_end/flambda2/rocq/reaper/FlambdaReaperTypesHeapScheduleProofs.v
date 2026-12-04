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

(* The proofs of FlambdaReaperTypesHeapScheduleSpec.v: those of
   FlambdaReaperTypesHeapProofs.v, with [types_facts] of the tables of the
   schedule (FlambdaReaperTypesScheduleProofs.v) in place of
   [least_either]. Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList OxCamlOption.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaPrimitiveSpec
  FlambdaSemanticsSpec FlambdaWellFormedSpec FlambdaReaperGraphSpec
  FlambdaReaperTraversal FlambdaReaperRebuild FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperFlowSpec FlambdaReaperLeastSpec FlambdaReaperLeastProofs
  FlambdaReaperLocalFields FlambdaReaperTypes FlambdaReaperTypesSpec
  FlambdaReaperTypesProofs FlambdaReaperTypesTermSpec
  FlambdaReaperTypesHeapSpec FlambdaReaperTypesUsedValuesSpec
  FlambdaReaperTypesHeapProofs FlambdaReaperScheduleSpec
  FlambdaReaperScheduleLocalSpec FlambdaReaperTypesHeapScheduleSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeGrammarProofs FlambdaTypeMeaningSpec FlambdaTypeMeaningProofs
  FlambdaTypingEnv FlambdaTypingEnvSpec FlambdaEnvAliases
  FlambdaEnvAliasesSpec.
From OxCamlFlambda2 Require FlambdaHeapProofs FlambdaClosuresProofs
  FlambdaReaperFlowProofs FlambdaReaperRebuildProofs
  FlambdaReaperClosuresExactProofs FlambdaReaperTypesTermProofs
  FlambdaReaperTypesHeapExitProofs FlambdaReaperTypesScheduleProofs
  FlambdaReaperTypesScheduleLocalProofs FlambdaReaperScheduleProofs
  FlambdaReaperScheduleLocalProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module TS.
  Import FlambdaReaperTypesScheduleProofs.
  Abbreviation types_facts := types_facts (only parsing).
  Abbreviation types_facts_of_schedule :=
    types_facts_of_schedule (only parsing).
  Abbreviation rewrite_type_sound_in_tf :=
    rewrite_type_sound_in_tf (only parsing).
  Abbreviation rewrite_symbol_type_sound_in_tf :=
    rewrite_symbol_type_sound_in_tf (only parsing).
  Abbreviation rewrite_result_type_sound_in_tf :=
    rewrite_result_type_sound_in_tf (only parsing).
End TS.
Module S.
  Import FlambdaReaperScheduleProofs.
  Abbreviation schedule_field_used_exact :=
    schedule_field_used_exact (only parsing).
End S.
Module SL.
  Import FlambdaReaperScheduleLocalProofs.
  Abbreviation schedule_local_field_used_exact :=
    schedule_local_field_used_exact (only parsing).
  Abbreviation schedule_local_checks :=
    schedule_local_checks (only parsing).
End SL.
Module TSL.
  Import FlambdaReaperTypesScheduleLocalProofs.
  Abbreviation types_facts_of_schedule_local :=
    types_facts_of_schedule_local (only parsing).
End TSL.

Local Abbreviation er := erase_locations.

Lemma sched_rewrite_type_sound_heap_gen (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (β : location -> location -> Prop)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (v v' : value),
    TS.types_facts is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_heap (graph_of_facts F) (solution_of_tables T) β statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    type_in_fragment_with loose valuation t ->
    rebuilt_under_heap (graph_of_facts F) (solution_of_tables T) β m v v' ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary fx (plain_context is_local F T sets) tenv canon fuel
         m t).
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst
    Hwhole Hcopies Ht Hv Hsat.
  apply (proj1 (type_satisfied_erase statics' valuation' v' _)).
  apply (TS.rewrite_type_sound_in_tf fx loose Hfx is_local F T sets tenv canon
           (erase_statics statics) (erase_statics statics')
           (erase_env valuation) (erase_env valuation') fuel m t (er v)
           (er v')).
  - exact Hsched.
  - exact Hlocal.
  - exact Hsets.
  - exact (typing_env_satisfied_strictly_erase _ _ _ Henv).
  - exact (env_in_fragment_erase _ _ _ Hfrag).
  - exact (statics_allocated_erase _ _ Halloc).
  - exact (statics_rebuilt_heap_erase _ _ _ _ _ Hst).
  - intros Hl. exact (static_sets_whole_erase _ _ _ (Hwhole Hl)).
  - exact (copies_valued_erase _ _ _ _ Hcopies).
  - exact (type_in_fragment_erase _ _ _ Ht).
  - exact (rebuilt_under_heap_erase _ _ _ _ _ _ Hv).
  - exact (proj2 (type_satisfied_erase _ _ _ _) Hsat).
Qed.

Lemma sched_rewrite_symbol_type_sound_heap_gen (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (β : location -> location -> Prop)
    (s : symbol) (allocated : statically_allocated_value),
    TS.types_facts is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_heap (graph_of_facts F) (solution_of_tables T) β statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    lookup s (static_values statics) = Some allocated ->
    type_satisfied statics' valuation' (Value_symbol s)
      (rewrite_symbol_type fx (plain_context is_local F T sets) tenv canon s).
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β s allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst
    Hwhole Hcopies Hl.
  apply (proj1 (type_satisfied_erase statics' valuation' (Value_symbol s) _)).
  apply (TS.rewrite_symbol_type_sound_in_tf fx loose Hfx is_local F T sets tenv
           canon (erase_statics statics) (erase_statics statics')
           (erase_env valuation) (erase_env valuation') s
           (erase_static allocated)).
  - exact Hsched.
  - exact Hlocal.
  - exact Hsets.
  - exact (typing_env_satisfied_strictly_erase _ _ _ Henv).
  - exact (env_in_fragment_erase _ _ _ Hfrag).
  - exact (statics_allocated_erase _ _ Halloc).
  - exact (statics_rebuilt_heap_erase _ _ _ _ _ Hst).
  - intros Hl'. exact (static_sets_whole_erase _ _ _ (Hwhole Hl')).
  - exact (copies_valued_erase _ _ _ _ Hcopies).
  - rewrite lookup_erase_statics, Hl. reflexivity.
Qed.

Lemma sched_rewrite_result_type_sound_heap_gen (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (β : location -> location -> Prop)
    (code_var type_var : variable) (v v' : value),
    TS.types_facts is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_heap (graph_of_facts F) (solution_of_tables T) β statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    Typing_env.find tenv (Name_var type_var) None <> None ->
    lookup type_var valuation = Some v ->
    rebuilt_value_heap (graph_of_facts F) (solution_of_tables T) β v
      (Node_variable code_var) v' ->
    type_satisfied statics' valuation' v'
      (rewrite_result_type fx (plain_context is_local F T sets) tenv canon
         code_var type_var).
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag Halloc
    Hst Hwhole Hcopies Hfind Hl Hv.
  apply (proj1 (type_satisfied_erase statics' valuation' v' _)).
  apply (TS.rewrite_result_type_sound_in_tf fx loose Hfx is_local F T sets tenv
           canon (erase_statics statics) (erase_statics statics')
           (erase_env valuation) (erase_env valuation') code_var type_var
           (er v) (er v')).
  - exact Hsched.
  - exact Hlocal.
  - exact Hsets.
  - exact (typing_env_satisfied_strictly_erase _ _ _ Henv).
  - exact (env_in_fragment_erase _ _ _ Hfrag).
  - exact (statics_allocated_erase _ _ Halloc).
  - exact (statics_rebuilt_heap_erase _ _ _ _ _ Hst).
  - intros Hl'. exact (static_sets_whole_erase _ _ _ (Hwhole Hl')).
  - exact (copies_valued_erase _ _ _ _ Hcopies).
  - exact Hfind.
  - rewrite lookup_erase_env, Hl. reflexivity.
  - exact (rebuilt_value_heap_erase _ _ _ _ _ _ Hv).
Qed.

(* The statements, for the fixes [fx]. *)
Lemma sched_rewrite_type_sound_heap_with_gen (fx : fixes) :
  fixes_sound fx -> schedule_rewrite_sound_heap_with fx.
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst
    Hcopies Ht Hv Hsat.
  exact (sched_rewrite_type_sound_heap_gen
           fx false Hfx is_local F T sets tenv canon
           statics statics' valuation valuation' β fuel m t v v'
           (TS.types_facts_of_schedule
              _ _ _ Hsched) Hlocal Hsets Henv Hfrag Halloc Hst
           (fun H => match diff_false_true H with end) Hcopies Ht Hv Hsat).
Qed.

Lemma sched_rewrite_unaliased_type_sound_heap_with_gen (fx : fixes) :
  fixes_sound fx -> schedule_rewrite_unaliased_sound_heap_with fx.
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst
    Hwhole Hcopies Ht Hv Hsat.
  exact (sched_rewrite_type_sound_heap_gen
           fx true Hfx is_local F T sets tenv canon
           statics statics' valuation valuation' β fuel m t v v'
           (TS.types_facts_of_schedule
              _ _ _ Hsched) Hlocal Hsets Henv Hfrag Halloc Hst
           (fun _ => Hwhole) Hcopies Ht Hv Hsat).
Qed.

Lemma sched_rewrite_symbol_type_sound_heap_with_gen (fx : fixes) :
  fixes_sound fx -> schedule_rewrite_symbol_sound_heap_with fx.
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β s allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst
    Hcopies Hl.
  exact (sched_rewrite_symbol_type_sound_heap_gen fx false Hfx is_local F T sets
           tenv canon statics statics' valuation valuation' β s allocated
           (TS.types_facts_of_schedule
              _ _ _ Hsched) Hlocal Hsets Henv Hfrag Halloc Hst
           (fun H => match diff_false_true H with end) Hcopies Hl).
Qed.

Lemma sched_rewrite_unaliased_symbol_type_sound_heap_with_gen (fx : fixes) :
  fixes_sound fx -> schedule_rewrite_unaliased_symbol_sound_heap_with fx.
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β s allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst
    Hwhole Hcopies Hl.
  exact (sched_rewrite_symbol_type_sound_heap_gen fx true Hfx is_local F T sets
           tenv canon statics statics' valuation valuation' β s allocated
           (TS.types_facts_of_schedule
              _ _ _ Hsched) Hlocal Hsets Henv Hfrag Halloc Hst
           (fun _ => Hwhole) Hcopies Hl).
Qed.

Lemma sched_rewrite_result_type_sound_heap_with_gen (fx : fixes) :
  fixes_sound fx -> schedule_rewrite_result_sound_heap_with fx.
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag
    Halloc Hst Hcopies Hfind Hl Hv.
  exact (sched_rewrite_result_type_sound_heap_gen fx false Hfx is_local F T sets
           tenv canon statics statics' valuation valuation' β code_var
           type_var v v'
           (TS.types_facts_of_schedule _ _ _ Hsched)
           Hlocal Hsets Henv Hfrag Halloc
           Hst (fun H => match diff_false_true H with end) Hcopies Hfind Hl
           Hv).
Qed.

Lemma sched_rewrite_unaliased_result_type_sound_heap_with_gen (fx : fixes) :
  fixes_sound fx -> schedule_rewrite_unaliased_result_sound_heap_with fx.
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag
    Halloc Hst Hwhole Hcopies Hfind Hl Hv.
  exact (sched_rewrite_result_type_sound_heap_gen fx true Hfx is_local F T sets
           tenv canon statics statics' valuation valuation' β code_var
           type_var v v'
           (TS.types_facts_of_schedule _ _ _ Hsched)
           Hlocal Hsets Henv Hfrag Halloc
           Hst (fun _ => Hwhole) Hcopies Hfind Hl Hv).
Qed.

Theorem schedule_rewrite_unaliased_result_sound_heap :
  schedule_rewrite_unaliased_result_sound_heap_statement.
Proof.
  exact (sched_rewrite_unaliased_result_type_sound_heap_with_gen
           _ all_fixes_sound).
Qed.

Theorem schedule_rewrite_unaliased_result_sound_heap_landed :
  schedule_rewrite_unaliased_result_sound_heap_landed_statement.
Proof.
  exact (sched_rewrite_unaliased_result_type_sound_heap_with_gen _
           landed_fixes_sound).
Qed.

Theorem schedule_rewrite_sound_heap : schedule_rewrite_sound_heap_statement.
Proof. exact (sched_rewrite_type_sound_heap_with_gen _ all_fixes_sound). Qed.

Theorem schedule_rewrite_sound_heap_landed :
  schedule_rewrite_sound_heap_landed_statement.
Proof. exact (sched_rewrite_type_sound_heap_with_gen _ landed_fixes_sound). Qed.

Theorem schedule_rewrite_symbol_sound_heap :
  schedule_rewrite_symbol_sound_heap_statement.
Proof.
  exact (sched_rewrite_symbol_type_sound_heap_with_gen _ all_fixes_sound).
Qed.

Theorem schedule_rewrite_symbol_sound_heap_landed :
  schedule_rewrite_symbol_sound_heap_landed_statement.
Proof.
  exact (sched_rewrite_symbol_type_sound_heap_with_gen _ landed_fixes_sound).
Qed.

Theorem schedule_rewrite_result_sound_heap :
  schedule_rewrite_result_sound_heap_statement.
Proof.
  exact (sched_rewrite_result_type_sound_heap_with_gen _ all_fixes_sound).
Qed.

Theorem schedule_rewrite_result_sound_heap_landed :
  schedule_rewrite_result_sound_heap_landed_statement.
Proof.
  exact (sched_rewrite_result_type_sound_heap_with_gen _ landed_fixes_sound).
Qed.

Theorem schedule_rewrite_unaliased_sound_heap :
  schedule_rewrite_unaliased_sound_heap_statement.
Proof.
  exact (sched_rewrite_unaliased_type_sound_heap_with_gen _ all_fixes_sound).
Qed.

Theorem schedule_rewrite_unaliased_sound_heap_landed :
  schedule_rewrite_unaliased_sound_heap_landed_statement.
Proof.
  exact (sched_rewrite_unaliased_type_sound_heap_with_gen _ landed_fixes_sound).
Qed.

Theorem schedule_rewrite_unaliased_symbol_sound_heap :
  schedule_rewrite_unaliased_symbol_sound_heap_statement.
Proof.
  exact (sched_rewrite_unaliased_symbol_type_sound_heap_with_gen
           _ all_fixes_sound).
Qed.

Theorem schedule_rewrite_unaliased_symbol_sound_heap_landed :
  schedule_rewrite_unaliased_symbol_sound_heap_landed_statement.
Proof.
  exact (sched_rewrite_unaliased_symbol_type_sound_heap_with_gen _
           landed_fixes_sound).
Qed.

(* With local fields. *)
Lemma sched_rewrite_type_sound_heap_local_gen (fx : fixes) :
  fixes_sound fx -> schedule_rewrite_sound_heap_local_with fx.
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst
    Hcopies Ht Hv Hsat.
  exact (sched_rewrite_type_sound_heap_gen
           fx false Hfx is_local F T sets tenv canon
           statics statics' valuation valuation' β fuel m t v v'
           (TSL.types_facts_of_schedule_local
              _ _ _ Hsched) Hlocal Hsets Henv Hfrag Halloc Hst
           (fun H => match diff_false_true H with end) Hcopies Ht Hv Hsat).
Qed.

Lemma sched_rewrite_unaliased_type_sound_heap_local_gen (fx : fixes) :
  fixes_sound fx -> schedule_rewrite_unaliased_sound_heap_local_with fx.
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst
    Hwhole Hcopies Ht Hv Hsat.
  exact (sched_rewrite_type_sound_heap_gen
           fx true Hfx is_local F T sets tenv canon
           statics statics' valuation valuation' β fuel m t v v'
           (TSL.types_facts_of_schedule_local
              _ _ _ Hsched) Hlocal Hsets Henv Hfrag Halloc Hst
           (fun _ => Hwhole) Hcopies Ht Hv Hsat).
Qed.

Lemma sched_rewrite_symbol_type_sound_heap_local_gen (fx : fixes) :
  fixes_sound fx -> schedule_rewrite_symbol_sound_heap_local_with fx.
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β s allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst
    Hcopies Hl.
  exact (sched_rewrite_symbol_type_sound_heap_gen fx false Hfx is_local F T sets
           tenv canon statics statics' valuation valuation' β s allocated
           (TSL.types_facts_of_schedule_local
              _ _ _ Hsched) Hlocal Hsets Henv Hfrag Halloc Hst
           (fun H => match diff_false_true H with end) Hcopies Hl).
Qed.

Lemma sched_rewrite_unaliased_symbol_type_sound_heap_local_gen (fx : fixes) :
  fixes_sound fx -> schedule_rewrite_unaliased_symbol_sound_heap_local_with fx.
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β s allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst
    Hwhole Hcopies Hl.
  exact (sched_rewrite_symbol_type_sound_heap_gen fx true Hfx is_local F T sets
           tenv canon statics statics' valuation valuation' β s allocated
           (TSL.types_facts_of_schedule_local
              _ _ _ Hsched) Hlocal Hsets Henv Hfrag Halloc Hst
           (fun _ => Hwhole) Hcopies Hl).
Qed.

Lemma sched_rewrite_result_type_sound_heap_local_gen (fx : fixes) :
  fixes_sound fx -> schedule_rewrite_result_sound_heap_local_with fx.
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag
    Halloc Hst Hcopies Hfind Hl Hv.
  exact (sched_rewrite_result_type_sound_heap_gen fx false Hfx is_local F T sets
           tenv canon statics statics' valuation valuation' β code_var
           type_var v v'
           (TSL.types_facts_of_schedule_local _ _ _ Hsched)
           Hlocal Hsets Henv Hfrag Halloc
           Hst (fun H => match diff_false_true H with end) Hcopies Hfind Hl
           Hv).
Qed.

Lemma sched_rewrite_unaliased_result_type_sound_heap_local_gen (fx : fixes) :
  fixes_sound fx -> schedule_rewrite_unaliased_result_sound_heap_local_with fx.
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' β code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag
    Halloc Hst Hwhole Hcopies Hfind Hl Hv.
  exact (sched_rewrite_result_type_sound_heap_gen fx true Hfx is_local F T sets
           tenv canon statics statics' valuation valuation' β code_var
           type_var v v'
           (TSL.types_facts_of_schedule_local _ _ _ Hsched)
           Hlocal Hsets Henv Hfrag Halloc
           Hst (fun _ => Hwhole) Hcopies Hfind Hl Hv).
Qed.

Theorem schedule_rewrite_sound_heap_local :
  schedule_rewrite_sound_heap_local_statement.
Proof. exact (sched_rewrite_type_sound_heap_local_gen _ all_fixes_sound). Qed.

Theorem schedule_rewrite_sound_heap_local_landed :
  schedule_rewrite_sound_heap_local_landed_statement.
Proof.
  exact (sched_rewrite_type_sound_heap_local_gen _ landed_fixes_sound).
Qed.

Theorem schedule_rewrite_symbol_sound_heap_local :
  schedule_rewrite_symbol_sound_heap_local_statement.
Proof.
  exact (sched_rewrite_symbol_type_sound_heap_local_gen _ all_fixes_sound).
Qed.

Theorem schedule_rewrite_symbol_sound_heap_local_landed :
  schedule_rewrite_symbol_sound_heap_local_landed_statement.
Proof.
  exact (sched_rewrite_symbol_type_sound_heap_local_gen _ landed_fixes_sound).
Qed.

Theorem schedule_rewrite_result_sound_heap_local :
  schedule_rewrite_result_sound_heap_local_statement.
Proof.
  exact (sched_rewrite_result_type_sound_heap_local_gen _ all_fixes_sound).
Qed.

Theorem schedule_rewrite_result_sound_heap_local_landed :
  schedule_rewrite_result_sound_heap_local_landed_statement.
Proof.
  exact (sched_rewrite_result_type_sound_heap_local_gen _ landed_fixes_sound).
Qed.

Theorem schedule_rewrite_unaliased_sound_heap_local :
  schedule_rewrite_unaliased_sound_heap_local_statement.
Proof.
  exact (sched_rewrite_unaliased_type_sound_heap_local_gen _ all_fixes_sound).
Qed.

Theorem schedule_rewrite_unaliased_sound_heap_local_landed :
  schedule_rewrite_unaliased_sound_heap_local_landed_statement.
Proof.
  exact (sched_rewrite_unaliased_type_sound_heap_local_gen
           _ landed_fixes_sound).
Qed.

Theorem schedule_unaliased_symbol_sound_heap_local :
  schedule_unaliased_symbol_sound_heap_local_statement.
Proof.
  exact (sched_rewrite_unaliased_symbol_type_sound_heap_local_gen _
           all_fixes_sound).
Qed.

Theorem schedule_unaliased_symbol_sound_heap_local_landed :
  schedule_unaliased_symbol_sound_heap_local_landed_statement.
Proof.
  exact (sched_rewrite_unaliased_symbol_type_sound_heap_local_gen _
           landed_fixes_sound).
Qed.

Theorem schedule_unaliased_result_sound_heap_local :
  schedule_unaliased_result_sound_heap_local_statement.
Proof.
  exact (sched_rewrite_unaliased_result_type_sound_heap_local_gen _
           all_fixes_sound).
Qed.

Theorem schedule_unaliased_result_sound_heap_local_landed :
  schedule_unaliased_result_sound_heap_local_landed_statement.
Proof.
  exact (sched_rewrite_unaliased_result_type_sound_heap_local_gen _
           landed_fixes_sound).
Qed.

Lemma sched_exported_types_sound_heap_gen (fx : fixes) :
  fixes_sound fx -> schedule_exported_types_sound_heap_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s
    k vs hp rd sym allocated Hlocal Hsched Hsets Hrel Hrun Hstep Henv Hfrag
    Hcopies Hl.
  destruct (Hrel n s k vs hp rd Hrun Hstep)
    as [Halloc (β & m & t & vs' & hp' & rd' & Hm & Ht & Hobs & _ & Hst)].
  exists m, t, vs', hp', rd'.
  split; [ exact Hm | split; [ exact Ht | split; [ exact Hobs | ] ] ].
  exact (sched_rewrite_symbol_type_sound_heap_gen fx false Hfx is_local _ T sets
           tenv canon (state_statics s) (state_statics t) valuation
           valuation' β sym allocated
           (TS.types_facts_of_schedule _ _ _ Hsched)
           Hlocal Hsets Henv
           Hfrag Halloc Hst (fun H => match diff_false_true H with end)
           Hcopies Hl).
Qed.

Lemma sched_exported_unaliased_types_sound_heap_gen (fx : fixes) :
  fixes_sound fx -> schedule_exported_unaliased_types_sound_heap_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s
    k vs hp rd sym allocated Hlocal Hsched Hsets Hrel Hrun Hstep Henv Hfrag
    Hcopies Hl.
  destruct (Hrel n s k vs hp rd Hrun Hstep)
    as [Halloc (β & m & t & vs' & hp' & rd' & Hm & Ht & Hobs & _ & Hst
                & Hwhole)].
  exists m, t, vs', hp', rd'.
  split; [ exact Hm | split; [ exact Ht | split; [ exact Hobs | ] ] ].
  exact (sched_rewrite_symbol_type_sound_heap_gen fx true Hfx is_local _ T sets
           tenv canon (state_statics s) (state_statics t) valuation
           valuation' β sym allocated
           (TS.types_facts_of_schedule _ _ _ Hsched)
           Hlocal Hsets Henv
           Hfrag Halloc Hst (fun _ => Hwhole) Hcopies Hl).
Qed.

Theorem schedule_exported_types_sound_heap :
  schedule_exported_types_sound_heap_statement.
Proof. exact (sched_exported_types_sound_heap_gen _ all_fixes_sound). Qed.

Theorem schedule_exported_types_sound_heap_landed :
  schedule_exported_types_sound_heap_landed_statement.
Proof. exact (sched_exported_types_sound_heap_gen _ landed_fixes_sound). Qed.

Theorem schedule_exported_unaliased_types_sound_heap :
  schedule_exported_unaliased_types_sound_heap_statement.
Proof.
  exact (sched_exported_unaliased_types_sound_heap_gen _ all_fixes_sound).
Qed.

Theorem schedule_exported_unaliased_types_sound_heap_landed :
  schedule_exported_unaliased_types_sound_heap_landed_statement.
Proof.
  exact (sched_exported_unaliased_types_sound_heap_gen _ landed_fixes_sound).
Qed.

Lemma sched_exported_types_sound_end_to_end_heap_local_gen (fx : fixes) :
  fixes_sound fx -> schedule_types_end_to_end_heap_local_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s
    k vs hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce
    Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  destruct (SL.schedule_local_checks is_local _ T Hsched) as [Hcheck Hlrs].
  destruct (rebuild_exit_relation_whole_heap_holds_local flag is_local u e T b
              Hlocal Hfrag Hdc Hrk Hwf Hexits Hcheck Hlrs
              (SL.schedule_local_field_used_exact
                 is_local _ T Hsched) Honce Hvals
              n s k vs hp rd Hrun Hstep)
    as [Halloc (β & m & t & vs' & hp' & rd' & Hm & Ht & Hobs & _ & Hst & _)].
  exists m, t, vs', hp', rd'.
  split; [ exact Hm | split; [ exact Ht | split; [ exact Hobs | ] ] ].
  exact (sched_rewrite_symbol_type_sound_heap_gen fx false Hfx is_local _ T sets
           tenv canon (state_statics s) (state_statics t) valuation
           valuation' β sym allocated
           (TSL.types_facts_of_schedule_local _ _ _ Hsched)
           Hlocal Hsets Henv Hfr
           Halloc Hst (fun H => match diff_false_true H with end) Hcopies Hl).
Qed.

Lemma sched_unaliased_types_end_to_end_heap_local_gen (fx : fixes) :
  fixes_sound fx -> schedule_unaliased_types_end_to_end_heap_local_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s
    k vs hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce
    Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  destruct (SL.schedule_local_checks is_local _ T Hsched) as [Hcheck Hlrs].
  destruct (rebuild_exit_relation_whole_heap_holds_local flag is_local u e T b
              Hlocal Hfrag Hdc Hrk Hwf Hexits Hcheck Hlrs
              (SL.schedule_local_field_used_exact
                 is_local _ T Hsched) Honce Hvals
              n s k vs hp rd Hrun Hstep)
    as [Halloc (β & m & t & vs' & hp' & rd' & Hm & Ht & Hobs & _ & Hst
                & Hwhole)].
  exists m, t, vs', hp', rd'.
  split; [ exact Hm | split; [ exact Ht | split; [ exact Hobs | ] ] ].
  exact (sched_rewrite_symbol_type_sound_heap_gen fx true Hfx is_local _ T sets
           tenv canon (state_statics s) (state_statics t) valuation
           valuation' β sym allocated
           (TSL.types_facts_of_schedule_local _ _ _ Hsched)
           Hlocal Hsets Henv Hfr
           Halloc Hst (fun _ => Hwhole) Hcopies Hl).
Qed.


(* Without the fix, from the exit relation that the checks of the tables
   of the schedule give. *)
Lemma sched_exported_types_sound_end_to_end_heap_gen (fx : fixes) :
  fixes_sound fx -> schedule_types_end_to_end_heap_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s
    k vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  exact (sched_exported_types_sound_heap_gen fx Hfx flag is_local u e T b sets
           tenv canon valuation valuation' n s k vs hp rd sym allocated
           Hlocal Hsched Hsets
           (rebuild_exit_relation_heap_holds flag is_local u e T b Hlocal
              Hslots Hfrag Hdc Hrk Hwf Hexits (proj2 Hsched)
              (S.schedule_field_used_exact is_local _ T Hsched) Honce Hvals)
           Hrun Hstep Henv Hfr Hcopies Hl).
Qed.

Lemma sched_unaliased_types_end_to_end_heap_gen (fx : fixes) :
  fixes_sound fx -> schedule_unaliased_types_end_to_end_heap_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s
    k vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  exact (sched_exported_unaliased_types_sound_heap_gen
           fx Hfx flag is_local u e T
           b sets tenv canon valuation valuation' n s k vs hp rd sym
           allocated Hlocal Hsched Hsets
           (rebuild_exit_relation_whole_heap_holds flag is_local u e T b
              Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits (proj2 Hsched)
              (S.schedule_field_used_exact is_local _ T Hsched) Honce Hvals)
           Hrun Hstep Henv Hfr Hcopies Hl).
Qed.


Theorem schedule_types_end_to_end_heap :
  schedule_types_end_to_end_heap_statement.
Proof.
  exact (sched_exported_types_sound_end_to_end_heap_gen _ all_fixes_sound).
Qed.

Theorem schedule_types_end_to_end_heap_landed :
  schedule_types_end_to_end_heap_landed_statement.
Proof.
  exact (sched_exported_types_sound_end_to_end_heap_gen _ landed_fixes_sound).
Qed.

Theorem schedule_unaliased_types_end_to_end_heap :
  schedule_unaliased_types_end_to_end_heap_statement.
Proof. exact (sched_unaliased_types_end_to_end_heap_gen _ all_fixes_sound). Qed.

Theorem schedule_unaliased_types_end_to_end_heap_landed :
  schedule_unaliased_types_end_to_end_heap_landed_statement.
Proof.
  exact (sched_unaliased_types_end_to_end_heap_gen _ landed_fixes_sound).
Qed.

Theorem schedule_types_end_to_end_heap_local :
  schedule_types_end_to_end_heap_local_statement.
Proof.
  exact (sched_exported_types_sound_end_to_end_heap_local_gen
           _ all_fixes_sound).
Qed.

Theorem schedule_types_end_to_end_heap_local_landed :
  schedule_types_end_to_end_heap_local_landed_statement.
Proof.
  exact (sched_exported_types_sound_end_to_end_heap_local_gen
           _ landed_fixes_sound).
Qed.

Theorem schedule_unaliased_types_end_to_end_heap_local :
  schedule_unaliased_types_end_to_end_heap_local_statement.
Proof.
  exact (sched_unaliased_types_end_to_end_heap_local_gen _ all_fixes_sound).
Qed.

Theorem schedule_unaliased_end_to_end_heap_local_landed :
  schedule_unaliased_end_to_end_heap_local_landed_statement.
Proof.
  exact (sched_unaliased_types_end_to_end_heap_local_gen _ landed_fixes_sound).
Qed.


Lemma sched_types_end_to_end_term_heap_gen (fx : fixes) :
  fixes_sound fx -> schedule_types_end_to_end_term_heap_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s
    k vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals.
  exact (sched_exported_types_sound_end_to_end_heap_gen
           fx Hfx flag is_local u e T
           b sets tenv canon valuation valuation' n s k vs hp rd sym allocated
           Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched Honce
           (FlambdaReaperTypesTermProofs.unit_of_values_exits e Hvals)).
Qed.

Lemma sched_unaliased_types_end_to_end_term_heap_gen (fx : fixes) :
  fixes_sound fx -> schedule_unaliased_types_end_to_end_term_heap_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s
    k vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals.
  exact (sched_unaliased_types_end_to_end_heap_gen fx Hfx flag is_local u e T
           b sets tenv canon valuation valuation' n s k vs hp rd sym allocated
           Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched Honce
           (FlambdaReaperTypesTermProofs.unit_of_values_exits e Hvals)).
Qed.

Lemma sched_types_end_to_end_term_heap_local_gen (fx : fixes) :
  fixes_sound fx -> schedule_types_end_to_end_term_heap_local_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s
    k vs hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce
    Hvals.
  exact (sched_exported_types_sound_end_to_end_heap_local_gen
           fx Hfx flag is_local
           u e T b sets tenv canon valuation valuation' n s k vs hp rd sym
           allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce
           (FlambdaReaperTypesTermProofs.unit_of_values_exits e Hvals)).
Qed.

Lemma sched_unaliased_types_end_to_end_term_heap_local_gen (fx : fixes) :
  fixes_sound fx -> schedule_unaliased_types_end_to_end_term_heap_local_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s
    k vs hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce
    Hvals.
  exact (sched_unaliased_types_end_to_end_heap_local_gen fx Hfx flag is_local
           u e T b sets tenv canon valuation valuation' n s k vs hp rd sym
           allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce
           (FlambdaReaperTypesTermProofs.unit_of_values_exits e Hvals)).
Qed.

Theorem schedule_types_end_to_end_term_heap :
  schedule_types_end_to_end_term_heap_statement.
Proof. exact (sched_types_end_to_end_term_heap_gen _ all_fixes_sound). Qed.

Theorem schedule_types_end_to_end_term_heap_landed :
  schedule_types_end_to_end_term_heap_landed_statement.
Proof. exact (sched_types_end_to_end_term_heap_gen _ landed_fixes_sound). Qed.

Theorem schedule_unaliased_types_end_to_end_term_heap :
  schedule_unaliased_types_end_to_end_term_heap_statement.
Proof.
  exact (sched_unaliased_types_end_to_end_term_heap_gen _ all_fixes_sound).
Qed.

Theorem schedule_unaliased_types_end_to_end_term_heap_landed :
  schedule_unaliased_types_end_to_end_term_heap_landed_statement.
Proof.
  exact (sched_unaliased_types_end_to_end_term_heap_gen _ landed_fixes_sound).
Qed.

Theorem schedule_types_end_to_end_term_heap_local :
  schedule_types_end_to_end_term_heap_local_statement.
Proof.
  exact (sched_types_end_to_end_term_heap_local_gen _ all_fixes_sound).
Qed.

Theorem schedule_types_end_to_end_term_heap_local_landed :
  schedule_types_end_to_end_term_heap_local_landed_statement.
Proof.
  exact (sched_types_end_to_end_term_heap_local_gen _ landed_fixes_sound).
Qed.

Theorem schedule_unaliased_types_end_to_end_term_heap_local :
  schedule_unaliased_types_end_to_end_term_heap_local_statement.
Proof.
  exact (sched_unaliased_types_end_to_end_term_heap_local_gen
           _ all_fixes_sound).
Qed.

Theorem schedule_unaliased_end_to_end_term_heap_local_landed :
  schedule_unaliased_end_to_end_term_heap_local_landed_statement.
Proof.
  exact (sched_unaliased_types_end_to_end_term_heap_local_gen _
           landed_fixes_sound).
Qed.
