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

(* The proofs of FlambdaReaperTypesScheduleSpec.v. Nothing here needs
   review.

   The proofs of FlambdaReaperTypesProofs.v read of a least solution
   ([least_either]) what [types_facts] holds: that it is closed, and the
   two facts of its derivations [usages_carry_sources] and
   [has_source_sources]; and, in [field_used_top_any_usage] and
   [field_used_as_alias], that no tuple is stale. Both a least solution
   ([types_facts_of_least]) and the tables of the schedule
   ([types_facts_of_schedule], from the two facts that
   FlambdaReaperScheduleProofs.v proves by an induction on the stages)
   have [types_facts]. The two lemmas that read that no tuple is stale
   are proved again of [types_facts] (section [Facts]), with a case on
   the guard of the rule of [closed] that they apply: where an
   allocation [c] of a field [f] that is not local has any usage,
   [any_usage_constructor] gives what [c] holds at [f] any usage, which
   is what the first concludes, and the test of [field_used_top] that
   [c] has any usage holds, which the second excludes. The lemmas of the
   rewriting that took a least solution ([refine_keeps], [closure_sound],
   [rewrite_sound] and the lemmas under the statements) are restated of
   [types_facts] (section [Sound_facts]), their proofs as they are; the
   lemmas of the section [Sound] of FlambdaReaperTypesProofs.v that they
   use, which read nothing of the solution but that it is closed, are
   read through abbreviations that give them the variables of the
   section. *)

From Stdlib Require Import ZArith List Bool Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList OxCamlOption.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaPrimitiveSpec
  FlambdaPrimitiveProofs FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperRebuild
  FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperFlowSpec FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperLeastProofs FlambdaReaperLocalFields FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperTypesProofs FlambdaReaperTypesTermSpec
  FlambdaReaperScheduleSpec
  FlambdaReaperScheduleExamplesSpec FlambdaReaperTypesScheduleSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeGrammarProofs FlambdaTypeMeaningSpec FlambdaTypeMeaningProofs
  FlambdaBindingTime FlambdaTypingEnv FlambdaTypingEnvSpec
  FlambdaTypingEnvProofs FlambdaExpandHead FlambdaExpandHeadSpec
  FlambdaExpandHeadProofs FlambdaTypeAccessSpec FlambdaProvers
  FlambdaTypeMeaningBoolSpec FlambdaTypeMeaningBoolProofs
  FlambdaEnvAliases FlambdaEnvAliasesSpec FlambdaEnvAliasesProofs.
From OxCamlFlambda2 Require FlambdaReaperUnboxing FlambdaReaperRebuildSpec
  FlambdaReaperScheduleProofs FlambdaReaperScheduleExamplesProofs
  FlambdaReaperTypesTermProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module S.
  Import FlambdaReaperScheduleProofs.
  Abbreviation sched_usages_flow := sched_usages_flow (only parsing).
  Abbreviation sched_has_source_allocation := sched_has_source_allocation
    (only parsing).
  Abbreviation schedule_field_used_exact := schedule_field_used_exact
    (only parsing).
End S.
Module SE.
  Import FlambdaReaperScheduleExamplesProofs.
  Abbreviation example_ok_spec := example_ok_spec (only parsing).
  Abbreviation example_ok_of := example_ok_of (only parsing).
  Abbreviation schedule_examples := schedule_examples (only parsing).
  Abbreviation no_local_slots := no_local_slots (only parsing).
End SE.
Module X.
  Import FlambdaReaperUnboxing.Examples.
  Abbreviation no_local := no_local (only parsing).
  Abbreviation interface := interface (only parsing).
End X.
Module TT.
  Import FlambdaReaperTypesTermProofs.
  Abbreviation unit_of_values_exits := unit_of_values_exits (only parsing).
End TT.

(* ======================================================================== *)
(* What the proofs read of the solution                                     *)
(* ======================================================================== *)

(* Tables closed under the rules, whose usages of a node carry the
   sources of the node (or have any source), and where a node with a
   source has any source or a source that has a source. *)
Definition types_facts (is_local : field -> bool) (F : facts) (T : tables)
    : Prop :=
  closed is_local (graph_of_facts F) (solution_of_tables T)
  ∧ (∀ x u : node,
       s_usages (solution_of_tables T) x u = true ->
       (∀ s : node,
          s_sources (solution_of_tables T) x s = true ->
          s_sources (solution_of_tables T) u s = true
          ∨ s_any_source (solution_of_tables T) u = true)
       ∧ (s_any_source (solution_of_tables T) x = true ->
          s_any_source (solution_of_tables T) u = true))
  ∧ (∀ x : node,
       s_has_source (solution_of_tables T) x = true ->
       s_any_source (solution_of_tables T) x = true
       ∨ ∃ y : node,
           s_sources (solution_of_tables T) x y = true
           ∧ s_has_source (solution_of_tables T) y = true).

Lemma types_facts_of_least (is_local : field -> bool) (F : facts)
    (T : tables) :
  least_either is_local F T -> types_facts is_local F T.
Proof.
  intros Hl. split; [ exact (least_closed_tables is_local F T Hl) | split ].
  - exact (usages_carry_sources is_local F T Hl).
  - exact (has_source_sources is_local F T Hl).
Qed.

Lemma types_facts_of_schedule (is_local : field -> bool) (F : facts)
    (T : tables) :
  schedule_solution is_local F T -> types_facts is_local F T.
Proof.
  intros [Hreach Hclosed].
  split; [ exact (check_closed_sound is_local F T Hclosed) | split ].
  - intros x u Hxu.
    destruct (S.sched_usages_flow is_local F T Hreach Hclosed x u Hxu)
      as [Hany Hsrc].
    split; [ | exact Hany ].
    intros s Hs. destruct (Hsrc s Hs) as [H | H]; [ right | left ]; exact H.
  - exact (S.sched_has_source_allocation is_local F T Hreach Hclosed).
Qed.

Section Facts.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Hypothesis Hfacts : types_facts is_local F T.

Local Abbreviation G := (graph_of_facts F).
Local Abbreviation sol := (solution_of_tables T).

Lemma tf_closed : closed is_local G sol.
Proof. exact (proj1 Hfacts). Qed.

Lemma tf_usages_carry_sources (x u : node) :
  s_usages sol x u = true ->
  (∀ s : node,
     s_sources sol x s = true ->
     s_sources sol u s = true ∨ s_any_source sol u = true)
  ∧ (s_any_source sol x = true -> s_any_source sol u = true).
Proof. exact (proj1 (proj2 Hfacts) x u). Qed.

Lemma tf_has_source_sources (x : node) :
  s_has_source sol x = true ->
  s_any_source sol x = true
  ∨ ∃ y : node, s_sources sol x y = true ∧ s_has_source sol y = true.
Proof. exact (proj2 (proj2 Hfacts) x). Qed.

Variable sets : list set_of_closures.

Local Abbreviation ctx := (plain_context is_local F T sets).
Local Abbreviation get_one_field_usage_of_constructors_spec :=
  (FlambdaReaperTypesProofs.get_one_field_usage_of_constructors_spec
     is_local F T sets)
  (only parsing).

(* A field of which [field_used_top] holds: what an allocation holds
   there has any usage. *)
Lemma tf_field_used_top_any_usage (c from : node) (f : field) :
  field_used_top ctx c f = true -> g_constructor G c f from ->
  s_any_usage sol from = true.
Proof.
  intros Htop Hcons. pose proof tf_closed as Hc.
  unfold field_used_top in Htop. cbn [plain_context rc_is_local] in Htop.
  apply andb_true_iff in Htop as [_ Htop].
  repeat apply orb_true_iff in Htop as [Htop | Htop].
  - apply andb_true_iff in Htop as [Hau Hnl].
    apply negb_true_iff in Hnl.
    exact (any_usage_constructor _ _ _ Hc c f from Hau Hcons Hnl).
  - apply existsb_exists in Htop as (u & Hu & Hy).
    apply existsb_exists in Hy as (y & Hy & Hauy).
    apply usages_of_iff in Hu. apply accessors_of_iff in Hy.
    destruct (is_local f) eqn:Hloc.
    + exact (any_usage_alias _ _ _ Hc y from Hauy
               (alias_local_constructor_usage _ _ _ Hc c u f y from Hloc
                  Hcons Hu Hy)).
    + (* The guard of [alias_constructor_usage]: where [c] has any usage,
         what it holds at a field that is not local has any usage. *)
      destruct (s_any_usage sol c) eqn:Hauc;
        [ exact (any_usage_constructor _ _ _ Hc c f from Hauc Hcons Hloc)
        | ].
      exact (any_usage_alias _ _ _ Hc y from Hauy
               (alias_constructor_usage _ _ _ Hc c u f y from Hcons Hu Hauc
                  Hy)).
  - apply andb_true_iff in Htop as [Hau Hread].
    apply existsb_exists in Hread as ([f' y] & Hin & Hy).
    apply andb_true_iff in Hy as [Hf Hauy]. cbn [fst snd] in Hf, Hauy.
    apply field_eqb_eq in Hf. subst f'.
    destruct (is_local f) eqn:Hloc;
      [ | exact (any_usage_constructor _ _ _ Hc c f from Hau Hcons Hloc) ].
    pose proof (escaping_field_rule _ _ _ Hc c f from Hau Hcons Hloc) as Hesc.
    assert (Hrf : s_reading_field sol f y = true).
    { cbn [solution_of_tables s_reading_field].
      apply mem_field_node_In. exact Hin. }
    exact (any_usage_alias _ _ _ Hc y from Hauy
             (alias_escaping_reading _ _ _ Hc f y from Hesc Hrf)).
  - apply andb_true_iff in Htop as [Htop Hsrc].
    apply andb_true_iff in Htop as [Hloc Hau].
    apply existsb_exists in Hsrc as (u & Hu & Hy).
    apply existsb_exists in Hy as (y & Hy & Hauy).
    apply (In_filter_map_fst u c) in Hu.
    apply accessors_of_iff in Hy.
    assert (Hsu : s_sources sol u c = true).
    { cbn [solution_of_tables s_sources]. apply mem_pair_In. exact Hu. }
    exact (any_usage_alias _ _ _ Hc y from Hauy
             (alias_local_accessor_source _ _ _ Hc u c f y from Hloc Hy Hsu
                Hcons)).
Qed.

(* A node of [field_used_as] of an allocation, where [field_used_top] does
   not hold: it has a use, not any usage, and is an alias of what the
   allocation holds there. *)
Lemma tf_field_used_as_alias (c from y : node) (f : field) :
  y ∈ field_used_as ctx c f -> g_constructor G c f from ->
  field_used_top ctx c f = false ->
  s_has_usage sol y = true ∧ s_any_usage sol y = false
  ∧ s_alias sol y from = true.
Proof.
  intros Hy Hcons Htop. pose proof tf_closed as Hc.
  assert (Hne : is_nil (constructors_of ctx c f) = false).
  { destruct (constructors_of ctx c f) eqn:Hl; [ | reflexivity ].
    apply (constructors_of_iff ctx) in Hcons. rewrite Hl in Hcons.
    destruct Hcons. }
  unfold field_used_as in Hy. unfold field_used_top in Htop.
  rewrite Hne in Hy, Htop.
  cbn [negb andb plain_context rc_is_local] in Hy, Htop.
  apply (proj1 (In_dedup_nodes y _)) in Hy.
  repeat apply orb_false_iff in Htop as [Htop ?].
  rename H into Hnone4, H0 into Hnone3, H1 into Hnone2.
  apply in_app_or in Hy as [Hy | Hy]; [ | apply in_app_or in Hy as [Hy | Hy] ].
  - apply in_flat_map in Hy as (u & Hu & Hy).
    apply In_filter_has_use in Hy as [Hy Hhu].
    apply usages_of_iff in Hu. apply accessors_of_iff in Hy.
    split; [ exact Hhu | split ].
    + apply not_true_iff_false. intros Hauy.
      apply not_true_iff_false in Hnone2. apply Hnone2.
      apply existsb_exists. exists u.
      split; [ apply usages_of_iff; exact Hu | ].
      apply existsb_exists. exists y.
      split; [ apply accessors_of_iff; exact Hy | exact Hauy ].
    + destruct (is_local f) eqn:Hloc.
      * exact (alias_local_constructor_usage _ _ _ Hc c u f y from Hloc Hcons
                 Hu Hy).
      * (* The guard of [alias_constructor_usage]: [c] has not any
           usage, as [field_used_top] does not hold. *)
        assert (Hauc : s_any_usage sol c = false).
        { rewrite ?Hloc in Htop. cbn [negb] in Htop.
          rewrite andb_true_r in Htop. exact Htop. }
        exact (alias_constructor_usage _ _ _ Hc c u f y from Hcons Hu Hauc
                 Hy).
  - destruct (any_usage ctx c) eqn:Hau; [ | destruct Hy ].
    apply in_map_iff in Hy as ([f' y'] & Hy' & Hin). cbn [snd] in Hy'.
    subst y'. apply filter_In in Hin as [Hin Hfy].
    apply andb_true_iff in Hfy as [Hf Hhu]. cbn [fst snd] in Hf, Hhu.
    apply field_eqb_eq in Hf. subst f'.
    destruct (is_local f) eqn:Hloc; [ | discriminate Htop ].
    split; [ exact Hhu | split ].
    + apply not_true_iff_false. intros Hauy.
      apply not_true_iff_false in Hnone3. apply Hnone3.
      apply existsb_exists. exists (f, y).
      split; [ exact Hin | cbn; rewrite field_eqb_refl; exact Hauy ].
    + pose proof (escaping_field_rule _ _ _ Hc c f from Hau Hcons Hloc)
        as Hesc.
      assert (Hrf : s_reading_field sol f y = true).
      { cbn [solution_of_tables s_reading_field].
        apply mem_field_node_In. exact Hin. }
      exact (alias_escaping_reading _ _ _ Hc f y from Hesc Hrf).
  - destruct (is_local f && any_usage ctx c) eqn:Hla; [ | destruct Hy ].
    apply andb_true_iff in Hla as [Hloc Hau].
    apply in_flat_map in Hy as (u & Hu & Hy).
    apply In_filter_has_use in Hy as [Hy Hhu].
    apply (In_filter_map_fst u c) in Hu. apply accessors_of_iff in Hy.
    assert (Hsu : s_sources sol u c = true).
    { cbn [solution_of_tables s_sources]. apply mem_pair_In. exact Hu. }
    split; [ exact Hhu | split ].
    + apply not_true_iff_false. intros Hauy.
      apply not_true_iff_false in Hnone4. apply Hnone4.
      cbn [andb]. apply existsb_exists. exists u.
      split; [ apply (In_filter_map_fst u c); exact Hu | ].
      apply existsb_exists. exists y.
      split; [ apply accessors_of_iff; exact Hy | exact Hauy ].
    + exact (alias_local_accessor_source _ _ _ Hc u c f y from Hloc Hy Hsu
               Hcons).
Qed.

(* [follow_field_for_set_of_closures] of a set whose closures all hold
   [from] at the value slot [w]: it holds where [from] is. *)
Lemma tf_follow_field_for_set_at (nodes : list (function_slot * node))
    (w : value_slot) (from : node) (m0 : rewrite_metadata) :
  (∀ (g : function_slot) (c : node),
     (g, c) ∈ nodes ->
     ∀ b : node, g_constructor G c (Field_value_slot w) b <-> b = from) ->
  follow_field_for_set_of_closures ctx nodes w = Some m0 ->
  metadata_at sol m0 from.
Proof.
  intros Hheld. pose proof tf_closed as Hc.
  unfold follow_field_for_set_of_closures.
  destruct (forallb _ nodes);
    [ intros [= <-]; intros a _ _; exact I | ].
  destruct nodes as [ | [g0 c0] rest];
    [ intros [= <-]; intros a _ _; exact I | ].
  assert (Hcons : ∀ c : node,
            c ∈ map snd ((g0, c0) :: rest) ->
            g_constructor G c (Field_value_slot w) from).
  { intros c Hcin. apply in_map_iff in Hcin as ([g c'] & Hc' & Hin).
    cbn [snd] in Hc'. subst c'. apply (Hheld g c Hin). reflexivity. }
  pose proof (get_single_field_source_spec ctx c0 (Field_value_slot w)) as Hs.
  destruct (get_single_field_source ctx c0 (Field_value_slot w))
    as [ | s | ]; [ discriminate | | ].
  - intros [= <-]. intros a Ha Hha. cbn [describes].
    destruct (Hs from (Hcons c0 (or_introl eq_refl))) as [Hnas Hone].
    destruct Ha as (_ & [Has | Hsrc] & _);
      [ exfalso; exact (bool_both _ Has Hnas) | ].
    exact (Hone a Hsrc Hha).
  - pose proof (get_one_field_usage_of_constructors_spec
                  (map snd ((g0, c0) :: rest)) (Field_value_slot w)) as Hu.
    destruct (get_one_field_usage_of_constructors ctx
                (map snd ((g0, c0) :: rest)) (Field_value_slot w))
      as [ | ys | ].
    + intros [= <-]. intros a Ha _. cbn [describes].
      destruct Ha as (_ & _ & _ & Hau & _). apply Hau.
      destruct Hu as (c & Hcin & Htop).
      exact (tf_field_used_top_any_usage c from _ Htop (Hcons c Hcin)).
    + intros [= <-]. intros a Ha Hha. cbn [describes].
      destruct (s_any_usage sol a) eqn:Hau; [ left; reflexivity | right ].
      intros z Hz. apply get_direct_usages_iff in Hz as (y & Hy & Hyz & Hhz).
      destruct Hu as [Hnot Hys]. destruct (Hys y Hy) as (c & Hcin & Hyc).
      destruct (tf_field_used_as_alias c from y _ Hyc (Hcons c Hcin)
                  (Hnot c Hcin)) as (Hhy & Hnay & Halias).
      destruct Ha as (_ & _ & _ & Hau_n & Hus_n).
      assert (Hnaf : s_any_usage sol from = false).
      { apply not_true_iff_false. intros H. rewrite (Hau_n H) in Hau.
        discriminate Hau. }
      pose proof (usages_alias _ _ _ Hc y from z Hyz Hnay Halias Hnaf)
        as Hfz.
      pose proof (has_usage_alias _ _ _ Hc y from Hhy Halias) as Hhf.
      destruct (Hus_n Hhf z Hfz) as [Haz | Haz];
        [ split; assumption | exfalso; exact (bool_both _ Haz Hau) ].
    + intros [= <-]. intros a _ _. exact I.
Qed.

(* It has an answer where [from] has a source. *)
Lemma tf_follow_field_for_set_some (nodes : list (function_slot * node))
    (w : value_slot) (from : node) :
  (∀ (g : function_slot) (c : node),
     (g, c) ∈ nodes ->
     ∀ b : node, g_constructor G c (Field_value_slot w) b <-> b = from) ->
  s_has_source sol from = true ->
  follow_field_for_set_of_closures ctx nodes w <> None.
Proof.
  intros Hheld Hhs. unfold follow_field_for_set_of_closures.
  destruct (forallb _ nodes); [ discriminate | ].
  destruct nodes as [ | [g0 c0] rest]; [ discriminate | ].
  pose proof (get_single_field_source_spec ctx c0 (Field_value_slot w)) as Hs.
  destruct (get_single_field_source ctx c0 (Field_value_slot w))
    as [ | s | ]; [ | discriminate | ].
  - exfalso.
    destruct (Hs from (proj2 (Hheld g0 c0 (or_introl eq_refl) from) eq_refl))
      as [Hnas Hno].
    destruct (tf_has_source_sources from Hhs) as [Has | (y & Hy & Hhy)];
      [ exact (bool_both _ Has Hnas) | exact (Hno y Hy Hhy) ].
  - destruct (get_one_field_usage_of_constructors ctx _ _); discriminate.
Qed.

End Facts.

(* ======================================================================== *)
(* The rewriting is sound                                                   *)
(* ======================================================================== *)

Section Sound_facts.

Variable fx : fixes.
Hypothesis Hfix_boxed : fix_boxed fx = true.
Hypothesis Hfix_fields : fix_alias fx = true ∨ fix_deleted_field fx = true.
Hypothesis Hfix_refine : fix_refine fx = true.
Hypothesis Hfix_null : fix_null fx = true.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Variable sets : list set_of_closures.
Variable tenv : Typing_env.t.
Variable canon : canon_fn.
Variables statics statics' : static_env.
Variables valuation valuation' : env.
Variable loose : bool.

Local Abbreviation ctx := (plain_context is_local F T sets).
Local Abbreviation G := (graph_of_facts F).
Local Abbreviation sol := (solution_of_tables T).

Hypothesis Hc : closed is_local G sol.
Hypothesis Hfacts : types_facts is_local F T.
Hypothesis Hlocal : is_local_slots_only is_local.
Hypothesis Hsets : sets_of_graph G sets.
Hypothesis Henv : typing_env_satisfied_strictly statics valuation tenv.
Hypothesis Hfrag : env_in_fragment_with loose valuation tenv.
Hypothesis Halloc : statics_allocated sol statics.
Hypothesis Hst : statics_rebuilt G sol statics statics'.
Hypothesis Hcopies : copies_valued tenv canon valuation valuation'.
Hypothesis Hwhole : loose = true -> static_sets_whole sol statics statics'.

(* The lemmas and definitions of the section [Sound] of
   FlambdaReaperTypesProofs.v that the proofs below use, with the
   variables of this section. *)
Local Abbreviation rebuilt_ext :=
  (FlambdaReaperTypesProofs.rebuilt_ext F T statics statics')
  (only parsing).
Local Abbreviation rw_sound_ext :=
  (FlambdaReaperTypesProofs.rw_sound_ext F T statics statics' valuation
     valuation' loose)
  (only parsing).
Local Abbreviation rw_alias :=
  (FlambdaReaperTypesProofs.rw_alias statics statics' valuation valuation'
     loose)
  (only parsing).
Local Abbreviation canonical_eval :=
  (FlambdaReaperTypesProofs.canonical_eval tenv statics valuation Henv)
  (only parsing).
Local Abbreviation closure_of_type :=
  (FlambdaReaperTypesProofs.closure_of_type tenv statics valuation Henv)
  (only parsing).
Local Abbreviation closure_rebuilt_view :=
  (FlambdaReaperTypesProofs.closure_rebuilt_view is_local F T statics
     statics' loose Hc Halloc Hst Hwhole)
  (only parsing).
Local Abbreviation closure_rule_inv :=
  (FlambdaReaperTypesProofs.closure_rule_inv fx is_local F T sets)
  (only parsing).
Local Abbreviation ext_const :=
  (FlambdaReaperTypesProofs.ext_const F T statics statics')
  (only parsing).
Local Abbreviation ext_kind :=
  (FlambdaReaperTypesProofs.ext_kind F T statics statics')
  (only parsing).
Local Abbreviation ext_of_const :=
  (FlambdaReaperTypesProofs.ext_of_const F T statics statics')
  (only parsing).
Local Abbreviation ext_unallocated :=
  (FlambdaReaperTypesProofs.ext_unallocated F T statics statics')
  (only parsing).
Local Abbreviation fields_forget :=
  (FlambdaReaperTypesProofs.fields_forget fx Hfix_fields is_local F T sets
     tenv canon statics statics' valuation valuation' loose Henv)
  (only parsing).
Local Abbreviation identity_sound :=
  (FlambdaReaperTypesProofs.identity_sound fx Hfix_boxed is_local F T sets
     tenv statics statics' valuation valuation' loose Hc Hlocal Henv Hfrag
     Halloc Hst)
  (only parsing).
Local Abbreviation rewrite_arbitrary_alias :=
  (FlambdaReaperTypesProofs.rewrite_arbitrary_alias fx is_local F T sets
     tenv canon statics statics' valuation valuation' loose Henv Hcopies)
  (only parsing).
Local Abbreviation rule_identity_not_forgets :=
  (FlambdaReaperTypesProofs.rule_identity_not_forgets fx is_local F T sets
     tenv)
  (only parsing).
Local Abbreviation sat_unknown_of_kind :=
  (FlambdaReaperTypesProofs.sat_unknown_of_kind statics statics' valuation
     valuation')
  (only parsing).

(* [refine_sets_of_closures] keeps the set of an allocation of a closure
   that the metadata describes. *)
Lemma refine_keeps_tf (m : rewrite_metadata) (slot : function_slot)
    (code_ids : list (function_slot * Or_unknown.t code_id))
    (mbl : must_be_local) (S0 : set_of_closures) (a : node) :
  forgets m = false -> describes sol m a ->
  g_constructor G a (Field_function_slot slot) a ->
  S0 ∈ sets -> closure_at S0 slot = a -> is_bound slot S0 = true ->
  (∀ p : function_slot * Or_unknown.t code_id,
     p ∈ code_ids -> is_bound (fst p) S0 = true) ->
  S0 ∈ fst (refine_sets_of_closures fx ctx m slot code_ids mbl).
Proof.
  intros Hm Hd Hself HS0 Hat Hbound Hcodes.
  pose proof (tf_closed is_local F T Hfacts) as Hc'.
  assert (Hcand :
            S0 ∈ filter
                   (fun set =>
                      forallb (fun p => is_bound (fst p) set) code_ids)
                   (filter (fun set => is_bound slot set) sets)).
  { apply filter_In. split; [ apply filter_In; split; assumption | ].
    apply forallb_forall. intros p Hp. exact (Hcodes p Hp). }
  assert (Hhs : s_has_source sol a = true).
  { exact (has_source_function_slot _ _ _ Hc' a _ a Hself eq_refl). }
  unfold refine_sets_of_closures. cbv zeta.
  destruct m as [ | s | | us | ]; cbn [forgets describes] in Hm, Hd;
    try discriminate.
  - subst s. cbn [fst]. apply filter_In. split; [ exact Hcand | ].
    rewrite Hat. cbn [mem_node existsb]. rewrite node_eqb_refl.
    reflexivity.
  - cbn [fst]. apply filter_In. split; [ exact Hcand | ].
    rewrite Hat. unfold any_usage. cbn [rc_tables plain_context].
    change (s_any_usage sol a || false = true). rewrite Hd. reflexivity.
  - match goal with
    | |- context [if is_nil ?l then _ else _] =>
      destruct (is_nil l) eqn:Hnil
    end;
      cbn [fst]; apply filter_In; split; try exact Hcand; rewrite Hat.
    + destruct Hd as [Hau | Hus].
      * change (s_any_usage sol a
                || subset_nodes us (get_direct_usages ctx [a]) = true).
        rewrite Hau. reflexivity.
      * apply orb_true_iff. right. unfold subset_nodes.
        apply forallb_forall. intros u Hu. apply mem_node_In.
        apply get_direct_usages_iff. exists a.
        split; [ left; reflexivity | exact (Hus u Hu) ].
    + destruct (s_any_usage sol a) eqn:Hau.
      * apply orb_true_iff. right. rewrite Hfix_refine. exact Hau.
      * apply orb_true_iff. left. apply mem_node_In.
        destruct Hd as [Hau' | Hus];
          [ first [ discriminate Hau'
                  | exfalso; exact (bool_both _ Hau' Hau) ] | ].
        apply In_intersect_all.
        { intros Habs. rewrite Habs in Hnil. discriminate Hnil. }
        intros l Hl. apply in_flat_map in Hl as (u & Hu & Hl).
        rewrite get_direct_sources_one in Hl.
        destruct (any_source ctx u) eqn:Hasu; [ destruct Hl | ].
        destruct Hl as [<- | []].
        destruct (Hus u Hu) as [Hau_u _].
        destruct (tf_usages_carry_sources is_local F T Hfacts a u Hau_u)
          as [Hcarry Hany].
        assert (Hnas : s_any_source sol a = false).
        { apply not_true_iff_false. intros Has.
          change (s_any_source sol u = false) in Hasu.
          rewrite (Hany Has) in Hasu. discriminate Hasu. }
        pose proof (sources_constructor _ _ _ Hc' a _ a Hself Hnas) as Haa.
        destruct (Hcarry a Haa) as [Hua | Has_u];
          [ | exfalso; exact (bool_both _ Has_u Hasu) ].
        apply In_dedup_nodes, In_filter_has_source.
        split; [ apply sources_of_iff; exact Hua | exact Hhs ].
Qed.

(* The rule of a closure, applied to a type that holds of a value of the
   first run, holds of what the second run has for it. *)
Lemma closure_sound_tf (rw : rewrite_metadata -> flambda_type -> flambda_type)
    (m : rewrite_metadata) (t : flambda_type) (v v' : value)
    (spec : closure_rewrite) :
  rw_sound_ext rw -> rw_alias rw ->
  type_in_fragment_with loose valuation t -> rebuilt_ext m v v' ->
  type_satisfied statics valuation v t ->
  rewrite_rule fx ctx tenv m t = Rule_closure spec ->
  type_satisfied statics' valuation' v' (rewrite_closure fx tenv rw spec t).
Proof.
  intros Hrw Hrwa Ht Hv Hsat Hrule.
  pose proof Hrule as Hrule0.
  unfold rewrite_rule in Hrule.
  destruct (forgets m) eqn:Hm; [ discriminate | ].
  destruct (kind t); try discriminate.
  destruct (Provers.meet_single_closures_entry tenv t)
    as [[[[[slot am] entry] ft] | | ] | ] eqn:Hmeet; try discriminate.
  destruct (meet_closures_head tenv t slot am entry ft Hmeet)
    as (e & known & isn & He & Hd & Hsingle).
  destruct (closure_of_type t e known am isn slot entry v He Hd Hsingle Hsat)
    as [-> | (fdecls & vs & case & Hcis & Hl & Hent & Hcase)].
  { rewrite (ext_const m Null v' Hv).
    apply (null_closure fx Hfix_null tenv statics' valuation' rw spec t).
    exact (null_closure_rule fx ctx tenv statics valuation Henv m t spec Hsat
             Hrule0). }
  destruct entry as [fts cts vsts].
  pose proof (expand_head_fragment valuation tenv Hfrag t e He Ht) as Hfr_e.
  unfold Expanded_type.to_type in Hfr_e. rewrite Hd in Hfr_e.
  destruct (closures_case_fragment valuation known am isn slot case fts cts
              vsts Hfr_e (lookup_in slot case known Hl) Hent)
    as (Hcl & Hvl & Hcta & Hvsf).
  destruct Hcase as (Hidx & Hentry & _).
  rewrite Hent in Hentry.
  apply closures_entry_lookup_iff in Hentry as (Hfts & Hcts_sat & Hvsts_sat).
  destruct (index_slots fdecls vs (case_index case) Hidx)
    as [Hidx_f Hidx_v].
  destruct (closure_rebuilt_view m v v' slot fdecls vs Hm Hv Hcis)
    as (sites & vs' & Hcis' & Hdesc & Hsites & Hslots & Hproj).
  pose proof (closure_in_set_slot statics v slot fdecls vs Hcis) as Hslot_b.
  destruct (proj1 (is_bound_lookup slot fdecls) Hslot_b) as [id Hlslot].
  destruct (Hsets fdecls sites slot id Hlslot Hsites)
    as (S0 & HS0 & HS0in & HS0b).
  (* The allocation of the closure, which the metadata describes. *)
  assert (Hself : g_constructor G (sites slot) (Field_function_slot slot)
                    (sites slot)).
  { apply (proj2 (Hsites slot id Hlslot slot (sites slot))).
    split; [ exact Hslot_b | reflexivity ]. }
  (* Its set. *)
  set (nodes0 := map (fun p : function_slot * (node * Or_unknown.t code_id) =>
                        (fst p, fst (snd p))) S0).
  assert (Hnodes : ∀ (g : function_slot) (c : node),
             (g, c) ∈ nodes0 -> is_bound g fdecls = true ∧ c = sites g).
  { intros g c Hin. apply in_map_iff in Hin as ([g' [c' code]] & Hp & Hin).
    cbn [fst snd] in Hp. injection Hp as <- <-.
    exact (HS0in g' c' code Hin). }
  assert (HS0slot : is_bound slot S0 = true) by exact (HS0b slot Hslot_b).
  assert (Hat_g : ∀ g : function_slot,
             is_bound g fdecls = true -> closure_at S0 g = sites g).
  { intros g Hg. unfold closure_at.
    destruct (proj1 (is_bound_lookup g S0) (HS0b g Hg)) as [[c code] HlS0].
    rewrite HlS0.
    exact (proj2 (HS0in g c code (lookup_in g (c, code) S0 HlS0))). }
  pose proof (Hat_g slot Hslot_b) as Hat_slot.
  assert (Hcodes :
            ∀ p : function_slot * Or_unknown.t code_id,
              p ∈ map (fun g => (g, entry_code_id (Closures_entry fts cts vsts)
                                      g))
                    (domain cts) ->
              is_bound (fst p) S0 = true).
  { intros p Hp. apply in_map_iff in Hp as (g & <- & Hg). cbn [fst].
    apply HS0b. rewrite <- among_domain. apply Hidx_f.
    apply (proj1 (all_among _ _) Hcl). apply among_In. exact Hg. }
  destruct (closure_rule_inv m slot am fts cts vsts _ spec Hrule)
    as (mbl0 & mbl & local_sets & first & rest & vsr & fsr
        & Hr & Hmem & Hf & Hspec).
  pose proof (refine_keeps_tf m slot _ mbl0 S0 (sites slot) Hm Hdesc Hself HS0
                Hat_slot HS0slot Hcodes) as HS0loc.
  rewrite Hr in HS0loc. cbn [fst] in HS0loc.
  (* The value slots of the closure that a closure of the set uses. *)
  assert (Hheld :
            ∀ (w : value_slot) (x : value),
              lookup w vs = Some x ->
              (∃ (g : function_slot) (c : node),
                 (g, c) ∈ nodes0
                 ∧ s_field_used sol c (Field_value_slot w) = true) ->
              ∃ (from : node) (x' : value),
                slot_held G fdecls sites w from
                ∧ s_has_source sol from = true ∧ s_has_usage sol from = true
                ∧ lookup w vs' = Some x' ∧ rebuilt_value G sol x from x').
  { intros w x Hx (g & c & Hin & Hfu).
    destruct (Hnodes g c Hin) as [Hgb ->].
    destruct (proj1 (is_bound_lookup g fdecls) Hgb) as [idg Hg].
    exact (proj1 (for_all_bindings_lookup _ _ vs) Hslots w x Hx g idg Hg
             Hfu). }
  assert (Hnodes_held :
            ∀ (w : value_slot) (from : node),
              slot_held G fdecls sites w from ->
              ∀ (g : function_slot) (c : node),
                (g, c) ∈ nodes0 ->
                ∀ b : node,
                  g_constructor G c (Field_value_slot w) b <-> b = from).
  { intros w from Hsh g c Hin b. destruct (Hnodes g c Hin) as [Hgb ->].
    destruct (proj1 (is_bound_lookup g fdecls) Hgb) as [idg Hg].
    exact (Hsh g idg Hg b). }
  assert (Hin_vs : ∀ w : value_slot,
             w ∈ domain vsts -> ∃ x : value, lookup w vs = Some x).
  { intros w Hw. apply is_bound_lookup. rewrite <- among_domain.
    apply Hidx_v. apply (proj1 (all_among _ _) Hvl). apply among_In.
    exact Hw. }
  (* The slots of the set. *)
  destruct (slots_of_local_set_shape ctx (domain vsts) (domain cts) S0)
    as (fsl & Hshape & Hfsl & Hfsl_md).
  destruct (local_value_slots_some ctx nodes0 (domain vsts)) as (vsl & Hvsl).
  { intros w Hw. destruct (Hin_vs w Hw) as [x Hx].
    destruct (follow_field_for_set_cases ctx nodes0 w) as [Hal | Huse];
      [ rewrite Hal; discriminate | ].
    destruct (Hheld w x Hx Huse) as (from & x' & Hsh & Hhsf & _).
    exact (tf_follow_field_for_set_some is_local F T Hfacts sets nodes0 w from
             (Hnodes_held w from Hsh) Hhsf). }
  assert (He0 : slots_of_local_set ctx (domain vsts) (domain cts) S0
                = Some (vsl, fsl)).
  { rewrite Hshape. fold nodes0. rewrite Hvsl. reflexivity. }
  pose proof (Hmem S0 (vsl, fsl) HS0loc He0) as He0in.
  pose proof (fold_join_covered ctx rest first (vsl, fsl) He0in) as Hcov.
  rewrite Hf in Hcov. destruct Hcov as [Hcov_v Hcov_f].
  cbn [fst snd] in Hcov_v, Hcov_f.
  (* The value slots of the rewritten type. *)
  assert (Hvs_kept :
            ∀ (w : value_slot) (mw : rewrite_metadata),
              lookup w vsr = Some mw ->
              ∃ (ty : flambda_type) (x : value) (from : node) (x' : value),
                lookup w vsts = Some ty ∧ lookup w vs = Some x
                ∧ lookup w vs' = Some x' ∧ rebuilt_value G sol x from x'
                ∧ s_has_usage sol from = true ∧ metadata_at sol mw from).
  { intros w mw Hw. destruct (Hcov_v w mw Hw) as (m0 & Hm0 & Hdm).
    destruct (local_value_slots_spec ctx nodes0 (domain vsts) vsl Hvsl w m0
                Hm0) as (Hwin & Hfol & Hne).
    destruct (Hin_vs w Hwin) as [x Hx].
    assert (Hwt : is_bound w vsts = true).
    { rewrite <- among_domain. apply among_In. exact Hwin. }
    destruct (proj1 (is_bound_lookup w vsts) Hwt) as [ty Hty].
    destruct (follow_field_for_set_cases ctx nodes0 w) as [Hal | Huse].
    { rewrite Hal in Hfol. injection Hfol as <-. contradiction. }
    destruct (Hheld w x Hx Huse)
      as (from & x' & Hsh & _ & Hhuf & Hx' & Hrv).
    exists ty, x, from, x'.
    split; [ exact Hty | split; [ exact Hx | split; [ exact Hx' | ] ] ].
    split; [ exact Hrv | split; [ exact Hhuf | ] ].
    intros a Ha Hha. apply Hdm.
    exact (tf_follow_field_for_set_at is_local F T Hfacts sets nodes0 w from m0
             (Hnodes_held w from Hsh) Hfol a Ha Hha). }
  (* The function slots of the rewritten type. *)
  assert (Hfs_kept :
            ∀ (g : function_slot) (p : rewrite_metadata * bool),
              lookup g fsr = Some p ->
              is_bound g cts = true ∧ is_bound g fdecls = true).
  { intros g p Hg. destruct (Hcov_f g p Hg) as (p0 & Hp0 & _).
    apply lookup_in in Hp0.
    assert (Hgin : g ∈ domain cts).
    { rewrite <- Hfsl. apply in_map_iff. exists (g, p0). auto. }
    assert (Hgc : among g (domain cts) = true) by (apply among_In; exact Hgin).
    split; [ rewrite <- among_domain; exact Hgc | ].
    rewrite <- among_domain. apply Hidx_f.
    exact (proj1 (all_among _ _) Hcl g Hgc). }
  (* The type. *)
  rewrite Hspec. unfold rewrite_closure. cbv zeta.
  cbn [cr_slot cr_function_types cr_closure_types cr_value_slots
    cr_alloc_mode cr_maybe_null].
  rewrite He.
  match goal with
  | |- context [at_least_this_closure ?s ?a ?b ?c ?d] =>
    assert (Hty' : type_satisfied statics' valuation' v'
                     (at_least_this_closure s a b c d))
  end.
  { apply at_least_this_closure_satisfied. exists fdecls, vs'.
    split; [ exact Hcis' | split; [ | split ] ].
    - rewrite !domain_map_keys. apply all_among. intros g Hg.
      rewrite among_domain in Hg |- *.
      destruct (proj1 (is_bound_lookup g fsr) Hg) as [p Hp].
      exact (proj2 (Hfs_kept g p Hp)).
    - rewrite domain_map_keys. apply all_among. intros w Hw.
      rewrite among_domain in Hw |- *.
      destruct (proj1 (is_bound_lookup w vsr) Hw) as [mw Hmw].
      destruct (Hvs_kept w mw Hmw) as (ty & x & from & x' & _ & _ & Hx' & _).
      apply is_bound_lookup. exists x'. exact Hx'.
    - apply closures_entry_lookup_iff. split; [ | split ].
      + intros g ft' code Hg Hcode.
        rewrite !lookup_map_keys in Hg.
        destruct (lookup g fsr) as [[mg erase] | ] eqn:Hgf;
          [ | discriminate Hg ].
        cbn [fst snd] in Hg. destruct erase; [ discriminate Hg | ].
        unfold entry_code_id in Hg.
        cbn [closures_entry_find_function_type] in Hg.
        destruct (lookup g fts) as [[ft1 | ] | ] eqn:Hlf; try discriminate Hg.
        injection Hg as <-. cbn [function_type_code_id].
        exact (Hfts g ft1 code Hlf Hcode).
      + intros g ty' closure' Hg Hproj'.
        rewrite !lookup_map_keys in Hg.
        destruct (lookup g fsr) as [[mg erase] | ] eqn:Hgf;
          [ | discriminate Hg ].
        apply some_inj in Hg. cbn [fst snd] in Hg. subst ty'.
        destruct (Hfs_kept g _ Hgf) as [Hgc Hgd].
        rewrite (destructure_closure_type e known am isn slot fts cts vsts g
                   Hd Hsingle).
        destruct (proj1 (is_bound_lookup g cts) Hgc) as [tyg Htyg].
        rewrite Htyg.
        destruct (Hcta g tyg (lookup_in g tyg cts Htyg)) as [Hlo Hfrg].
        destruct (Hproj g closure' Hgd Hproj') as (c & Hpc & Hun & Hcu).
        pose proof (Hcts_sat g tyg c Htyg Hpc) as Hsc.
        destruct (is_alias tyg) eqn:Hal.
        * (* An alias: to a constant or a symbol, kept. *)
          unfold is_alias in Hal.
          destruct (get_alias_opt tyg) as [s | ] eqn:Ha; [ | discriminate ].
          destruct (proj1 (get_alias_satisfied _ _ c tyg s Ha) Hsc)
            as [Hs _].
          rewrite (Hun (proj2 Hfrg s (kind tyg) c
                          (get_alias_in_aliases tyg s Ha) Hs)).
          apply (Hrwa mg tyg c); [ | exact Hfrg | exact Hsc ].
          unfold is_alias. rewrite Ha. reflexivity.
        * (* Not an alias: the closure, rebuilt with its set, under the
             metadata of its slot, which describes its allocation. *)
          destruct Hlo as [Hlo | Habs]; [ | discriminate Habs ].
          apply (Hrw mg tyg c closure' Hfrg); [ right | exact Hsc ].
          apply (Hcu Hlo mg).
          destruct (Hcov_f g (mg, erase) Hgf) as (pe & Hpe & Hdp).
          apply Hdp. rewrite (Hfsl_md g pe Hpe), (Hat_g g Hgd).
          reflexivity.
      + intros w ty' contents Hw Hcont.
        rewrite lookup_map_keys in Hw.
        destruct (lookup w vsr) as [mw | ] eqn:Hwv; [ | discriminate Hw ].
        apply some_inj in Hw. cbn [fst snd] in Hw. subst ty'.
        destruct (Hvs_kept w mw Hwv)
          as (ty & x & from & x' & Hty & Hx & Hx' & Hrv & Hhuf & Hatf).
        rewrite Hx' in Hcont. injection Hcont as <-.
        rewrite (destructure_env_var e known am isn slot fts cts vsts w Hd
                   Hsingle), Hty.
        apply (Hrw mw ty x x').
        * exact (Hvsf w ty (lookup_in w ty vsts Hty)).
        * left. right. exists from.
          split; [ exact Hrv | split; [ exact Hatf | intros _; exact Hhuf ] ].
        * exact (Hvsts_sat w ty x Hty Hx). }
  destruct (fix_null fx && expanded_maybe_null tenv t); [ | exact Hty' ].
  unfold at_least_this_closure, create_closures, non_null_value in Hty' |- *.
  apply maybe_null_of_not_null. exact Hty'.
Qed.


(* The rewriting, by induction on its fuel. *)
Lemma rewrite_sound_tf (fuel : nat) :
  rw_sound_ext (rewrite_arbitrary fx ctx tenv canon fuel)
  ∧ rw_sound_ext (rewrite fx ctx tenv canon fuel).
Proof.
  induction fuel as [ | fuel [IHa IHr]]; split; intros m t v v' Ht Hv Hsat.
  - exact (sat_unknown_of_kind v v' t Hsat (ext_kind m v v' Hv)).
  - exact (sat_unknown_of_kind v v' t Hsat (ext_kind m v v' Hv)).
  - cbn [rewrite_arbitrary].
    destruct (get_alias_opt t) as [s | ] eqn:Ha;
      [ | exact (IHr m t v v' Ht Hv Hsat) ].
    pose proof (proj1 (get_alias_satisfied _ _ v t s Ha) Hsat) as [Hs Hkt].
    pose proof (proj2 Ht s (kind t) v (get_alias_in_aliases t s Ha) Hs)
      as Hunalloc.
    destruct (Typing_env.get_canonical_simple_exn tenv
                (Some Name_mode.in_types) None s)
      as [[[x | sym | c] | ] | ] eqn:Hcan;
      try exact (sat_unknown_of_kind v v' t Hsat
                   (ext_kind m v v' Hv)).
    + destruct (fix_alias fx && forgets m);
        [ exact (sat_unknown_of_kind v v' t Hsat
                   (ext_kind m v v' Hv)) | ].
      rewrite (ext_unallocated m v v' Hunalloc Hv).
      apply alias_satisfied. split; [ | exact Hkt ].
      change (value_of_name valuation' (canon (Name_var x) (kind t) m)
              = Some v).
      rewrite (Hcopies s (Name_var x) (kind t) m Hcan). exact Hs.
    + destruct (fix_alias fx && forgets m);
        [ exact (sat_unknown_of_kind v v' t Hsat
                   (ext_kind m v v' Hv)) | ].
      rewrite (ext_unallocated m v v' Hunalloc Hv).
      apply alias_satisfied. split; [ | exact Hkt ].
      change (value_of_name valuation' (canon (Name_symbol sym) (kind t) m)
              = Some v).
      rewrite (Hcopies s (Name_symbol sym) (kind t) m Hcan). exact Hs.
    + pose proof (canonical_eval s (Const c) Hcan) as Hceq.
      rewrite Hs in Hceq. cbn in Hceq. injection Hceq as <-.
      apply (IHr m (type_for_const c) (Value_const c) v').
      * apply type_for_const_fragment.
      * exact Hv.
      * apply type_for_const_satisfied.
  - cbn [rewrite].
    destruct (rewrite_rule fx ctx tenv m t) as [ | | spec] eqn:Hrule.
    + exact (identity_sound (rewrite_arbitrary fx ctx tenv canon fuel) IHa
               (fields_forget fuel) m t v v'
               (rule_identity_not_forgets m t Hrule) Ht Hv Hsat).
    + exact (sat_unknown_of_kind v v' t Hsat
               (ext_kind m v v' Hv)).
    + exact (closure_sound_tf (rewrite_arbitrary fx ctx tenv canon fuel) m t v
               v' spec IHa (rewrite_arbitrary_alias fuel IHa) Ht Hv Hsat
               Hrule).
Qed.

End Sound_facts.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The rewriting is sound in the fragment of [loose]. *)
Lemma rewrite_type_sound_in_tf (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (v v' : value),
    types_facts is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    type_in_fragment_with loose valuation t ->
    rebuilt_under (graph_of_facts F) (solution_of_tables T) m v v' ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary fx (plain_context is_local F T sets) tenv canon fuel
         m t).
Proof.
  intros (Hb & Hal & Hr & Hn) is_local F T sets tenv canon statics statics'
    valuation valuation' fuel m t v v' Hfacts Hlocal Hsets Henv Hfrag Halloc
    Hst Hwhole Hcopies Ht Hv Hsat.
  exact (proj1 (rewrite_sound_tf fx Hb Hal Hr Hn
                  is_local F T sets tenv canon statics statics' valuation
                  valuation' loose (tf_closed is_local F T Hfacts)
                  Hfacts Hlocal Hsets Henv Hfrag Halloc Hst Hcopies Hwhole
                  fuel)
           m t v v' Ht (or_introl Hv) Hsat).
Qed.

(* The type of a symbol in the fragment of [loose]. *)
Lemma rewrite_symbol_type_sound_in_tf (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (s : symbol) (allocated : statically_allocated_value),
    types_facts is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    lookup s (static_values statics) = Some allocated ->
    type_satisfied statics' valuation' (Value_symbol s)
      (rewrite_symbol_type fx (plain_context is_local F T sets) tenv canon s).
Proof.
  intros (Hb & Hal & Hr & Hn) is_local F T sets tenv canon statics statics'
    valuation valuation' s allocated Hfacts Hlocal Hsets Henv Hfrag Halloc Hst
    Hwhole Hcopies Hl.
  unfold rewrite_symbol_type, rewrite_concrete_type_of.
  set (ty := concrete_type_of tenv (Name_symbol s) Value).
  assert (Hty : type_in_fragment_with loose valuation ty
                ∧ type_satisfied statics valuation (Value_symbol s) ty).
  { unfold ty, concrete_type_of.
    destruct (Typing_env.find tenv (Name_symbol s) (Some Value))
      as [ty0 | ] eqn:Hf.
    - split; [ exact (find_fragment valuation tenv Hfrag _ _ ty0 Hf) | ].
      exact (find_satisfied_strictly statics valuation tenv (Name_symbol s)
               (Some Value) ty0 (Value_symbol s) Henv Hf eq_refl).
    - split; [ apply unknown_fragment | apply unknown_satisfied;
                                         reflexivity ]. }
  destruct Hty as [Hfr Hsat].
  pose proof (metadata_for_name_at (plain_context is_local F T sets)
                (Node_symbol s)) as [Hat Hhu].
  apply (proj2 (rewrite_sound_tf fx Hb Hal Hr Hn
                  is_local F T sets tenv canon statics statics' valuation
                  valuation' loose (tf_closed is_local F T Hfacts)
                  Hfacts Hlocal Hsets Henv Hfrag Halloc Hst Hcopies Hwhole
                  (rewrite_fuel tenv ty))
           _ ty (Value_symbol s) (Value_symbol s) Hfr);
    [ | exact Hsat ].
  left. right. exists (Node_symbol s).
  split; [ | split; [ exact Hat | exact Hhu ] ].
  cbn [rebuilt_value].
  split; [ reflexivity | split; [ exact (Halloc s allocated Hl) | auto ] ].
Qed.

(* The type of a result in the fragment of [loose]. *)
Lemma rewrite_result_type_sound_in_tf (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (code_var type_var : variable) (v v' : value),
    types_facts is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    Typing_env.find tenv (Name_var type_var) None <> None ->
    lookup type_var valuation = Some v ->
    rebuilt_value (graph_of_facts F) (solution_of_tables T) v
      (Node_variable code_var) v' ->
    type_satisfied statics' valuation' v'
      (rewrite_result_type fx (plain_context is_local F T sets) tenv canon
         code_var type_var).
Proof.
  intros (Hb & Hal & Hr & Hn) is_local F T sets tenv canon statics statics'
    valuation valuation' code_var type_var v v' Hfacts Hlocal Hsets Henv Hfrag
    Halloc Hst Hwhole Hcopies Hfind Hl Hv.
  unfold rewrite_result_type, rewrite_concrete_type_of, kind_of_name.
  destruct (Typing_env.find tenv (Name_var type_var) None) as [ty0 | ] eqn:Hf;
    [ | contradiction ].
  unfold concrete_type_of. rewrite (find_with_kind tenv _ ty0 Hf).
  pose proof (find_fragment valuation tenv Hfrag _ _ ty0 Hf) as Hfr.
  pose proof (find_satisfied_strictly statics valuation tenv (Name_var type_var)
                None ty0 v Henv Hf Hl) as Hsat.
  pose proof (metadata_for_name_at (plain_context is_local F T sets)
                (Node_variable code_var)) as [Hat Hhu].
  apply (proj2 (rewrite_sound_tf fx Hb Hal Hr Hn
                  is_local F T sets tenv canon statics statics' valuation
                  valuation' loose (tf_closed is_local F T Hfacts)
                  Hfacts Hlocal Hsets Henv Hfrag Halloc Hst Hcopies Hwhole
                  (rewrite_fuel tenv ty0))
           _ ty0 v v' Hfr);
    [ | exact Hsat ].
  left. right. exists (Node_variable code_var).
  split; [ exact Hv | split; [ exact Hat | exact Hhu ] ].
Qed.

(* ======================================================================== *)
(* The metadata of a value slot                                             *)
(* ======================================================================== *)

Theorem schedule_follow_field_at : schedule_follow_field_at_statement.
Proof.
  intros is_local F T sets nodes w from m Hsched Hheld Hm.
  exact (tf_follow_field_for_set_at is_local F T
           (types_facts_of_schedule is_local F T Hsched) sets nodes w from m
           Hheld Hm).
Qed.

Theorem schedule_follow_field_some : schedule_follow_field_some_statement.
Proof.
  intros is_local F T sets nodes w from Hsched Hheld Hhs.
  exact (tf_follow_field_for_set_some is_local F T
           (types_facts_of_schedule is_local F T Hsched) sets nodes w from
           Hheld Hhs).
Qed.

(* ======================================================================== *)
(* The rewriting                                                            *)
(* ======================================================================== *)

Lemma schedule_rewrite_type_sound_gen (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (v v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    type_in_fragment_with loose valuation t ->
    rebuilt_under (graph_of_facts F) (solution_of_tables T) m v v' ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary fx (plain_context is_local F T sets) tenv canon fuel
         m t).
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' fuel m t v v' Hsched.
  exact (rewrite_type_sound_in_tf fx loose Hfx is_local F T sets tenv canon
           statics statics' valuation valuation' fuel m t v v'
           (types_facts_of_schedule is_local F T Hsched)).
Qed.

Lemma schedule_rewrite_symbol_type_sound_gen (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (s : symbol) (allocated : statically_allocated_value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    lookup s (static_values statics) = Some allocated ->
    type_satisfied statics' valuation' (Value_symbol s)
      (rewrite_symbol_type fx (plain_context is_local F T sets) tenv canon s).
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' s allocated Hsched.
  exact (rewrite_symbol_type_sound_in_tf fx loose Hfx is_local F T sets tenv
           canon statics statics' valuation valuation' s allocated
           (types_facts_of_schedule is_local F T Hsched)).
Qed.

Lemma schedule_rewrite_result_type_sound_gen (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (code_var type_var : variable) (v v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    Typing_env.find tenv (Name_var type_var) None <> None ->
    lookup type_var valuation = Some v ->
    rebuilt_value (graph_of_facts F) (solution_of_tables T) v
      (Node_variable code_var) v' ->
    type_satisfied statics' valuation' v'
      (rewrite_result_type fx (plain_context is_local F T sets) tenv canon
         code_var type_var).
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' code_var type_var v v' Hsched.
  exact (rewrite_result_type_sound_in_tf fx loose Hfx is_local F T sets tenv
           canon statics statics' valuation valuation' code_var type_var v v'
           (types_facts_of_schedule is_local F T Hsched)).
Qed.

Theorem schedule_rewrite_type_sound :
  schedule_rewrite_type_sound_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hcopies.
  apply (schedule_rewrite_type_sound_gen all_fixes false all_fixes_sound);
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_type_sound_landed :
  schedule_rewrite_type_sound_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hcopies.
  apply (schedule_rewrite_type_sound_gen landed_fixes false
           landed_fixes_sound);
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_unaliased_type_sound :
  schedule_rewrite_unaliased_type_sound_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_type_sound_gen all_fixes true all_fixes_sound);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_rewrite_unaliased_type_sound_landed :
  schedule_rewrite_unaliased_type_sound_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_type_sound_gen landed_fixes true
           landed_fixes_sound);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_rewrite_symbol_type_sound :
  schedule_rewrite_symbol_type_sound_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation' s
    allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst.
  apply (schedule_rewrite_symbol_type_sound_gen all_fixes false
           all_fixes_sound);
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_symbol_type_sound_landed :
  schedule_rewrite_symbol_type_sound_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation' s
    allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst.
  apply (schedule_rewrite_symbol_type_sound_gen landed_fixes false
           landed_fixes_sound);
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_unaliased_symbol_type_sound :
  schedule_rewrite_unaliased_symbol_type_sound_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation' s
    allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_symbol_type_sound_gen all_fixes true
           all_fixes_sound);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_unaliased_symbol_type_sound_landed :
  schedule_unaliased_symbol_type_sound_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation' s
    allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_symbol_type_sound_gen landed_fixes true
           landed_fixes_sound);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_rewrite_result_type_sound :
  schedule_rewrite_result_type_sound_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst.
  apply (schedule_rewrite_result_type_sound_gen all_fixes false all_fixes_sound
           is_local F T sets tenv canon statics statics' valuation
           valuation');
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_result_type_sound_landed :
  schedule_rewrite_result_type_sound_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst.
  apply (schedule_rewrite_result_type_sound_gen landed_fixes false
           landed_fixes_sound
           is_local F T sets tenv canon statics statics' valuation
           valuation');
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_unaliased_result_type_sound :
  schedule_rewrite_unaliased_result_type_sound_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_result_type_sound_gen all_fixes true all_fixes_sound
           is_local F T sets tenv canon statics statics' valuation
           valuation');
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_unaliased_result_type_sound_landed :
  schedule_unaliased_result_type_sound_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_result_type_sound_gen landed_fixes true
           landed_fixes_sound
           is_local F T sets tenv canon statics statics' valuation
           valuation');
    try assumption.
  intros _. exact Hwhole.
Qed.

(* ======================================================================== *)
(* The two runs                                                             *)
(* ======================================================================== *)

Lemma schedule_exported_types_sound_gen (fx : fixes) :
  fixes_sound fx -> schedule_exported_types_sound_with fx.
Proof.
  intros Hfx flag is_local u e T preserve_direct_calls sets tenv canon
    valuation valuation' n s k vs hp rd sym allocated Hlocal Hsched Hsets
    Hrel Hrun Hstep Henv Hfrag Hcopies Hl.
  destruct (Hrel n s k vs hp rd Hrun Hstep)
    as [Halloc (m & t & vs' & rd' & Hrun' & Hstep' & Hst)].
  exists m, t, vs', rd'. split; [ exact Hrun' | split; [ exact Hstep' | ] ].
  apply (schedule_rewrite_symbol_type_sound_gen fx false Hfx is_local
           (traverse_unit flag u e) T sets tenv canon (state_statics s)
           (state_statics t) valuation valuation' sym allocated);
    try assumption.
  intros H. discriminate H.
Qed.

Lemma schedule_exported_unaliased_types_sound_gen (fx : fixes) :
  fixes_sound fx -> schedule_exported_unaliased_types_sound_with fx.
Proof.
  intros Hfx flag is_local u e T preserve_direct_calls sets tenv canon
    valuation valuation' n s k vs hp rd sym allocated Hlocal Hsched Hsets
    Hrel Hrun Hstep Henv Hfrag Hcopies Hl.
  destruct (Hrel n s k vs hp rd Hrun Hstep)
    as [Halloc (m & t & vs' & rd' & Hrun' & Hstep' & Hst & Hwhole)].
  exists m, t, vs', rd'. split; [ exact Hrun' | split; [ exact Hstep' | ] ].
  apply (schedule_rewrite_symbol_type_sound_gen fx true Hfx is_local
           (traverse_unit flag u e) T sets tenv canon (state_statics s)
           (state_statics t) valuation valuation' sym allocated);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_exported_types_sound :
  schedule_exported_types_sound_statement.
Proof. exact (schedule_exported_types_sound_gen all_fixes all_fixes_sound).
Qed.

Theorem schedule_exported_types_sound_landed :
  schedule_exported_types_sound_landed_statement.
Proof.
  exact (schedule_exported_types_sound_gen landed_fixes landed_fixes_sound).
Qed.

Theorem schedule_exported_unaliased_types_sound :
  schedule_exported_unaliased_types_sound_statement.
Proof.
  exact (schedule_exported_unaliased_types_sound_gen all_fixes
           all_fixes_sound).
Qed.

Theorem schedule_exported_unaliased_types_sound_landed :
  schedule_exported_unaliased_types_sound_landed_statement.
Proof.
  exact (schedule_exported_unaliased_types_sound_gen landed_fixes
           landed_fixes_sound).
Qed.

(* With no premise on the runs: the tables of the schedule pass the
   checks that [rebuild_exit_relation_holds] asks. *)
Lemma schedule_exported_types_sound_end_to_end_gen (fx : fixes) :
  fixes_sound fx -> schedule_exported_types_sound_end_to_end_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s k
    vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  apply (schedule_exported_types_sound_gen fx Hfx flag is_local u e T b sets
           tenv canon valuation valuation' n s k vs hp rd sym allocated
           Hlocal Hsched Hsets);
    try assumption.
  exact (rebuild_exit_relation_holds flag is_local u e T b Hlocal Hslots
           Hfrag Hdc Hrk Hwf Hexits (proj2 Hsched)
           (S.schedule_field_used_exact is_local _ T Hsched) Honce Hvals).
Qed.

Lemma schedule_exported_unaliased_types_sound_end_to_end_gen (fx : fixes) :
  fixes_sound fx ->
  schedule_exported_unaliased_types_sound_end_to_end_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s k
    vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  apply (schedule_exported_unaliased_types_sound_gen fx Hfx flag is_local u
           e T b sets tenv canon valuation valuation' n s k vs hp rd sym
           allocated Hlocal Hsched Hsets);
    try assumption.
  exact (rebuild_exit_relation_whole_holds flag is_local u e T b Hlocal
           Hslots Hfrag Hdc Hrk Hwf Hexits (proj2 Hsched)
           (S.schedule_field_used_exact is_local _ T Hsched) Honce Hvals).
Qed.

Theorem schedule_types_end_to_end :
  schedule_types_end_to_end_statement.
Proof.
  exact (schedule_exported_types_sound_end_to_end_gen all_fixes
           all_fixes_sound).
Qed.

Theorem schedule_types_end_to_end_landed :
  schedule_types_end_to_end_landed_statement.
Proof.
  exact (schedule_exported_types_sound_end_to_end_gen landed_fixes
           landed_fixes_sound).
Qed.

Theorem schedule_unaliased_types_end_to_end :
  schedule_unaliased_types_end_to_end_statement.
Proof.
  exact (schedule_exported_unaliased_types_sound_end_to_end_gen all_fixes
           all_fixes_sound).
Qed.

Theorem schedule_unaliased_types_end_to_end_landed :
  schedule_unaliased_types_end_to_end_landed_statement.
Proof.
  exact (schedule_exported_unaliased_types_sound_end_to_end_gen landed_fixes
           landed_fixes_sound).
Qed.

(* With the check of the term in place of [exits_of_values]. *)
Lemma schedule_types_end_to_end_term_gen (fx : fixes) :
  fixes_sound fx -> schedule_types_end_to_end_term_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s k
    vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals.
  exact (schedule_exported_types_sound_end_to_end_gen fx Hfx flag is_local u
           e T b sets tenv canon valuation valuation' n s k vs hp rd sym
           allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched Honce
           (TT.unit_of_values_exits e Hvals)).
Qed.

Lemma schedule_unaliased_types_end_to_end_term_gen (fx : fixes) :
  fixes_sound fx -> schedule_unaliased_types_end_to_end_term_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s k
    vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals.
  exact (schedule_exported_unaliased_types_sound_end_to_end_gen fx Hfx flag
           is_local u e T b sets tenv canon valuation valuation' n s k vs hp
           rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
           Honce (TT.unit_of_values_exits e Hvals)).
Qed.

Theorem schedule_types_end_to_end_term :
  schedule_types_end_to_end_term_statement.
Proof. exact (schedule_types_end_to_end_term_gen all_fixes all_fixes_sound).
Qed.

Theorem schedule_types_end_to_end_term_landed :
  schedule_types_end_to_end_term_landed_statement.
Proof.
  exact (schedule_types_end_to_end_term_gen landed_fixes landed_fixes_sound).
Qed.

Theorem schedule_unaliased_types_end_to_end_term :
  schedule_unaliased_types_end_to_end_term_statement.
Proof.
  exact (schedule_unaliased_types_end_to_end_term_gen all_fixes
           all_fixes_sound).
Qed.

Theorem schedule_unaliased_types_end_to_end_term_landed :
  schedule_unaliased_types_end_to_end_term_landed_statement.
Proof.
  exact (schedule_unaliased_types_end_to_end_term_gen landed_fixes
           landed_fixes_sound).
Qed.

(* ======================================================================== *)
(* The units with no least solution                                         *)
(* ======================================================================== *)

(* The checks of the term that the statements ask besides those of the
   rebuild, on each unit. *)
Lemma types_examples_ok :
  forallb (fun e => variables_bound_once e && unit_of_values e)
    ScheduleExamples.units
  = true.
Proof. vm_compute. reflexivity. Qed.

Theorem schedule_types_examples : schedule_types_examples_statement.
Proof.
  intros e He.
  pose proof types_examples_ok as H. rewrite forallb_forall in H.
  pose proof (H e He) as Hok.
  apply andb_true_iff in Hok as [Honce Hvals].
  split; [ exact Honce | split; [ exact Hvals | ] ].
  intros b sets tenv canon valuation valuation' n s k vs hp rd sym allocated.
  cbv zeta. intros Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  destruct (SE.example_ok_spec e (SE.example_ok_of e He))
    as (Hfrag & Hargs & Hkinded & Hwf & Hexits).
  exact (schedule_types_end_to_end_term Auto X.no_local X.interface e _ b
           sets tenv canon valuation valuation' n s k vs hp rd sym allocated
           SE.no_local_slots (or_introl (fun _ => eq_refl)) Hfrag Hargs
           Hkinded Hwf Hexits (SE.schedule_examples e He) Honce Hvals Hsets
           Hrun Hstep Henv Hfr Hcopies Hl).
Qed.
