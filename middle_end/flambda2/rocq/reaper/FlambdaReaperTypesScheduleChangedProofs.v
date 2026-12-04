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

(* The proofs of FlambdaReaperTypesScheduleChangedSpec.v. Nothing here
   needs review.

   The sections of FlambdaReaperTypesProofs.v from [Constructor_fields]
   to [Unstored] and the lemmas between them, repeated here as they are,
   with [types_facts] (FlambdaReaperTypesScheduleProofs.v) in place of a
   least solution: the lemmas of that file that they read of a least
   solution are those of FlambdaReaperTypesScheduleProofs.v and
   FlambdaReaperTypesScheduleUnboxedProofs.v of [types_facts], under the
   same names here. *)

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
  FlambdaReaperTypesSpec FlambdaReaperTypesProofs
  FlambdaReaperScheduleSpec FlambdaReaperScheduleLocalSpec
  FlambdaReaperTypesScheduleProofs FlambdaReaperTypesScheduleUnboxedProofs
  FlambdaReaperTypesScheduleChangedSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeGrammarProofs FlambdaTypeMeaningSpec FlambdaTypeMeaningProofs
  FlambdaBindingTime FlambdaTypingEnv FlambdaTypingEnvSpec
  FlambdaTypingEnvProofs FlambdaExpandHead FlambdaExpandHeadSpec
  FlambdaExpandHeadProofs FlambdaTypeAccessSpec FlambdaProvers
  FlambdaTypeMeaningBoolSpec FlambdaTypeMeaningBoolProofs
  FlambdaEnvAliases FlambdaEnvAliasesSpec FlambdaEnvAliasesProofs.
From OxCamlFlambda2 Require FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesCallsSimProofs
  FlambdaReaperUnboxingRefinesClosuresSimProofs FlambdaReaperUnboxingProofs
  FlambdaReaperTypesScheduleLocalProofs.
Import ListNotations.

Module TSL.
  Import FlambdaReaperTypesScheduleLocalProofs.
  Abbreviation types_facts_of_schedule_local :=
    types_facts_of_schedule_local (only parsing).
End TSL.

(* The lemmas of FlambdaReaperTypesProofs.v that read a least solution,
   as those of FlambdaReaperTypesScheduleProofs.v of [types_facts]. *)
Local Abbreviation least_either := types_facts (only parsing).
Local Abbreviation least_closed_tables := tf_closed (only parsing).
Local Abbreviation rewrite_sound := rewrite_sound_tf (only parsing).
Local Abbreviation usages_carry_sources := tf_usages_carry_sources
  (only parsing).
Local Abbreviation has_source_sources := tf_has_source_sources
  (only parsing).
Local Abbreviation field_used_top_any_usage := tf_field_used_top_any_usage
  (only parsing).
Local Abbreviation field_used_as_alias := tf_field_used_as_alias
  (only parsing).
Local Abbreviation follow_field_for_set_at := tf_follow_field_for_set_at
  (only parsing).
Local Abbreviation follow_field_for_set_some := tf_follow_field_for_set_some
  (only parsing).
Local Abbreviation refine_keeps := refine_keeps_tf (only parsing).
Local Abbreviation closure_sound := closure_sound_tf (only parsing).

Section Constructor_fields.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Variable sets : list set_of_closures.
Hypothesis Hleast : least_either is_local F T.

Local Abbreviation ctx := (plain_context is_local F T sets).
Local Abbreviation G := (graph_of_facts F).
Local Abbreviation sol := (solution_of_tables T).

(* The queries of FlambdaReaperUnboxing.v, read back. *)
Lemma has_constructor_agree (c : node) (f : field) :
  U.has_constructor F c f = negb (is_nil (constructors_of ctx c f)).
Proof.
  apply Bool.eq_iff_eq_true. unfold U.has_constructor. rewrite existsb_exists.
  split.
  - intros ([[b f'] from] & Hin & Hb). apply andb_true_iff in Hb as [Hb Hf].
    apply node_eqb_eq in Hb. apply field_eqb_eq in Hf. subst.
    assert (Hfrom : from ∈ constructors_of ctx b f')
      by (apply constructors_of_iff; exact Hin).
    destruct (constructors_of ctx b f'); [ destruct Hfrom | reflexivity ].
  - intros H. destruct (constructors_of ctx c f) as [ | from l] eqn:E;
      [ discriminate H | ].
    assert (Hfrom : from ∈ constructors_of ctx c f)
      by (rewrite E; left; reflexivity).
    apply constructors_of_iff in Hfrom.
    exists (c, f, from). split; [ exact Hfrom | ].
    cbn. rewrite node_eqb_refl, field_eqb_refl. reflexivity.
Qed.

Lemma uses_of_iff (c u : node) :
  u ∈ U.uses_of T c <-> s_usages sol c u = true.
Proof.
  unfold U.uses_of. rewrite in_flat_map. cbn [solution_of_tables s_usages].
  rewrite mem_pair_In. split.
  - intros ([x y] & Hin & Hu). destruct (node_eqb x c) eqn:E;
      [ | destruct Hu ].
    destruct Hu as [<- | []]. apply node_eqb_eq in E. subst. exact Hin.
  - intros Hin. exists (c, u). split; [ exact Hin | ].
    cbn. rewrite node_eqb_refl. left. reflexivity.
Qed.

Lemma sourced_by_iff (c u : node) :
  u ∈ U.sourced_by T c <-> s_sources sol u c = true.
Proof.
  unfold U.sourced_by. rewrite in_flat_map. cbn [solution_of_tables s_sources].
  rewrite mem_pair_In. split.
  - intros ([x y] & Hin & Hu). destruct (node_eqb y c) eqn:E;
      [ | destruct Hu ].
    destruct Hu as [<- | []]. apply node_eqb_eq in E. subst. exact Hin.
  - intros Hin. exists (u, c). split; [ exact Hin | ].
    cbn. rewrite node_eqb_refl. left. reflexivity.
Qed.

Lemma types_sourced_by_iff (c u : node) :
  u ∈ sourced_by ctx c <-> s_sources sol u c = true.
Proof.
  unfold sourced_by. rewrite In_filter_map_fst.
  cbn [solution_of_tables s_sources]. rewrite mem_pair_In. reflexivity.
Qed.

Lemma read_into_any_usage_iff (u : node) (f : field) :
  U.read_into_any_usage F T u f = true
  <-> ∃ y : node, g_accessor G y f u ∧ s_any_usage sol y = true.
Proof.
  unfold U.read_into_any_usage. rewrite existsb_exists. split.
  - intros ([[v f'] u'] & Hin & H). apply andb_true_iff in H as [H Hau].
    apply andb_true_iff in H as [Hu Hf]. apply node_eqb_eq in Hu.
    apply field_eqb_eq in Hf. subst. exists v. split; [ exact Hin | ].
    exact Hau.
  - intros (y & Hin & Hau). exists (y, f, u). split; [ exact Hin | ].
    cbn. rewrite node_eqb_refl, field_eqb_refl. exact Hau.
Qed.

Lemma read_into_iff (u y : node) (f : field) :
  y ∈ U.read_into F T u f
  <-> g_accessor G y f u ∧ s_has_usage sol y = true.
Proof.
  unfold U.read_into. rewrite in_flat_map. split.
  - intros ([[v f'] u'] & Hin & H).
    destruct (node_eqb u u' && field_eqb f f' && mem_node v (t_has_usage T))
      eqn:E; [ | destruct H ].
    destruct H as [<- | []].
    apply andb_true_iff in E as [E Hhu]. apply andb_true_iff in E as [Hu Hf].
    apply node_eqb_eq in Hu. apply field_eqb_eq in Hf. subst.
    split; [ exact Hin | exact Hhu ].
  - intros [Hin Hhu]. exists (y, f, u). split; [ exact Hin | ].
    cbn. rewrite node_eqb_refl, field_eqb_refl.
    cbn [solution_of_tables s_has_usage] in Hhu. rewrite Hhu. left.
    reflexivity.
Qed.

Lemma existsb_accessors_iff (u : node) (f : field) :
  existsb (any_usage ctx) (accessors_of ctx f u) = true
  <-> ∃ y : node, g_accessor G y f u ∧ s_any_usage sol y = true.
Proof.
  rewrite existsb_exists. split.
  - intros (y & Hy & Hau). apply accessors_of_iff in Hy. exists y. auto.
  - intros (y & Hy & Hau). exists y.
    split; [ apply accessors_of_iff; exact Hy | exact Hau ].
Qed.

Lemma field_used_top_agree (c : node) (f : field) :
  U.field_used_top F T is_local c f = field_used_top ctx c f.
Proof.
  assert (E1 : ∀ l l' : list node,
             (∀ u, u ∈ l <-> u ∈ l') ->
             existsb (fun usage => U.read_into_any_usage F T usage f) l
             = existsb (fun u => existsb (any_usage ctx) (accessors_of ctx f u))
                 l').
  { intros l l' Hl. apply Bool.eq_iff_eq_true. rewrite !existsb_exists.
    split.
    - intros (u & Hu & H). apply Hl in Hu.
      apply read_into_any_usage_iff in H.
      exists u. split; [ exact Hu | apply existsb_accessors_iff; exact H ].
    - intros (u & Hu & H). apply Hl in Hu.
      apply existsb_accessors_iff in H.
      exists u. split; [ exact Hu | apply read_into_any_usage_iff; exact H ].
  }
  unfold U.field_used_top, field_used_top. rewrite has_constructor_agree.
  rewrite (E1 (U.uses_of T c) (usages_of ctx c)).
  2: { intros u. rewrite uses_of_iff, usages_of_iff. reflexivity. }
  rewrite (E1 (U.sourced_by T c) (sourced_by ctx c)).
  2: { intros u. rewrite sourced_by_iff, types_sourced_by_iff. reflexivity. }
  assert (E2 : ∀ l : list (field * node),
             existsb (fun '(f', x) => field_eqb f f' && mem_node x
                                        (t_any_usage T)) l
             = existsb (fun p => field_eqb (fst p) f
                                 && any_usage ctx (snd p)) l).
  { induction l as [ | [f' x] l IH]; [ reflexivity | ].
    cbn [existsb fst snd]. rewrite IH, field_eqb_sym. reflexivity. }
  rewrite E2. reflexivity.
Qed.

Lemma field_used_as_agree (c y : node) (f : field) :
  y ∈ U.field_used_as F T is_local c f <-> y ∈ field_used_as ctx c f.
Proof.
  assert (E1 : ∀ l l' : list node,
             (∀ u, u ∈ l <-> u ∈ l') ->
             y ∈ flat_map (fun usage => U.read_into F T usage f) l
             <-> y ∈ flat_map (fun u => filter (has_use ctx)
                                          (accessors_of ctx f u)) l').
  { intros l l' Hl. rewrite !in_flat_map. split.
    - intros (u & Hu & H). apply Hl in Hu. apply read_into_iff in H as [H1 H2].
      exists u. split; [ exact Hu | ]. apply In_filter_has_use.
      split; [ apply accessors_of_iff; exact H1 | exact H2 ].
    - intros (u & Hu & H). apply Hl in Hu.
      apply In_filter_has_use in H as [H1 H2]. apply accessors_of_iff in H1.
      exists u. split; [ exact Hu | apply read_into_iff; auto ]. }
  unfold U.field_used_as, field_used_as. rewrite has_constructor_agree.
  destruct (is_nil (constructors_of ctx c f)); cbn [negb]; [ reflexivity | ].
  rewrite In_dedup_nodes, !in_app_iff.
  rewrite (E1 (U.uses_of T c) (usages_of ctx c)).
  2: { intros u. rewrite uses_of_iff, usages_of_iff. reflexivity. }
  cbn [plain_context rc_is_local]. unfold any_usage.
  cbn [plain_context rc_tables].
  destruct (mem_node c (t_any_usage T));
    [ rewrite andb_true_r | rewrite andb_false_r; reflexivity ].
  assert (E3 : y ∈ (if is_local f
                    then flat_map (fun usage => U.read_into F T usage f)
                           (U.sourced_by T c)
                    else [])
               <-> y ∈ (if is_local f
                        then flat_map (fun u => filter (has_use ctx)
                                                  (accessors_of ctx f u))
                               (sourced_by ctx c)
                        else [])).
  { destruct (is_local f); [ | reflexivity ].
    apply E1. intros u. rewrite sourced_by_iff, types_sourced_by_iff.
    reflexivity. }
  rewrite E3. apply or_iff_compat_l. apply or_iff_compat_r.
  rewrite in_flat_map, in_map_iff. split.
  - intros ([f' x] & Hin & H).
    destruct (field_eqb f f' && mem_node x (t_has_usage T)) eqn:E;
      [ | destruct H ].
    destruct H as [-> | []]. exists (f', y). split; [ reflexivity | ].
    apply filter_In. split; [ exact Hin | ]. cbn. rewrite field_eqb_sym.
    exact E.
  - intros ([f' x] & <- & Hin). apply filter_In in Hin as [Hin E].
    exists (f', x). split; [ exact Hin | ]. cbn in E |- *.
    rewrite field_eqb_sym in E. unfold has_use in E. cbn in E.
    rewrite E. left. reflexivity.
Qed.

(* A field of [field_used_top] or [field_used_as] is used. *)
Lemma field_used_top_used (c : node) (f : field) :
  field_used_top ctx c f = true -> s_field_used sol c f = true.
Proof.
  intros Htop. pose proof (least_closed_tables is_local F T Hleast) as Hc.
  unfold field_used_top in Htop. cbn [plain_context rc_is_local] in Htop.
  apply andb_true_iff in Htop as [Hne Htop].
  destruct (constructors_of ctx c f) as [ | from l] eqn:E;
    [ discriminate Hne | ].
  assert (Hcons : g_constructor G c f from).
  { apply (constructors_of_iff ctx). rewrite E. left. reflexivity. }
  repeat apply orb_true_iff in Htop as [Htop | Htop].
  - apply andb_true_iff in Htop as [Hau Hnl]. apply negb_true_iff in Hnl.
    exact (field_used_any_usage _ _ _ Hc c f from Hcons Hau Hnl).
  - apply existsb_exists in Htop as (u & Hu & Hy).
    apply existsb_accessors_iff in Hy as (y & Hy & Hauy).
    apply usages_of_iff in Hu.
    exact (field_used_usage _ _ _ Hc c f from u y Hcons Hu Hy
             (has_usage_any _ _ _ Hc y Hauy)).
  - apply andb_true_iff in Htop as [Hau Hread].
    apply existsb_exists in Hread as ([f' x] & Hin & Hx).
    apply andb_true_iff in Hx as [Hf Haux]. cbn [fst snd] in Hf, Haux.
    apply field_eqb_eq in Hf. subst f'.
    assert (Hrf : s_reading_field sol f x = true).
    { cbn [solution_of_tables s_reading_field].
      apply mem_field_node_In. exact Hin. }
    exact (field_used_reading _ _ _ Hc c f from x Hcons Hau Hrf
             (has_usage_any _ _ _ Hc x Haux)).
  - apply andb_true_iff in Htop as [Htop Hsrc].
    apply andb_true_iff in Htop as [Hloc Hau].
    apply existsb_exists in Hsrc as (u & Hu & Hy).
    apply existsb_accessors_iff in Hy as (y & Hy & Hauy).
    apply types_sourced_by_iff in Hu.
    exact (field_used_local_source _ _ _ Hc u c f from y Hcons Hu Hloc Hau Hy
             (has_usage_any _ _ _ Hc y Hauy)).
Qed.

Lemma field_used_as_used (c y : node) (f : field) :
  y ∈ field_used_as ctx c f -> s_field_used sol c f = true.
Proof.
  intros Hy. pose proof (least_closed_tables is_local F T Hleast) as Hc.
  unfold field_used_as in Hy.
  destruct (constructors_of ctx c f) as [ | from l] eqn:E; [ destruct Hy | ].
  assert (Hcons : g_constructor G c f from).
  { apply (constructors_of_iff ctx). rewrite E. left. reflexivity. }
  cbn [is_nil] in Hy. apply (proj1 (In_dedup_nodes y _)) in Hy.
  apply in_app_or in Hy as [Hy | Hy]; [ | apply in_app_or in Hy as [Hy | Hy] ].
  - apply in_flat_map in Hy as (u & Hu & Hy).
    apply In_filter_has_use in Hy as [Hy Hhu].
    apply usages_of_iff in Hu. apply accessors_of_iff in Hy.
    exact (field_used_usage _ _ _ Hc c f from u y Hcons Hu Hy Hhu).
  - destruct (any_usage ctx c) eqn:Hau; [ | destruct Hy ].
    apply in_map_iff in Hy as ([f' y'] & Hy' & Hin). cbn [snd] in Hy'.
    subst y'. apply filter_In in Hin as [Hin Hfy].
    apply andb_true_iff in Hfy as [Hf Hhu]. cbn [fst snd] in Hf, Hhu.
    apply field_eqb_eq in Hf. subst f'.
    assert (Hrf : s_reading_field sol f y = true).
    { cbn [solution_of_tables s_reading_field].
      apply mem_field_node_In. exact Hin. }
    exact (field_used_reading _ _ _ Hc c f from y Hcons Hau Hrf Hhu).
  - destruct (rc_is_local ctx f && any_usage ctx c) eqn:Hla;
      [ | destruct Hy ].
    apply andb_true_iff in Hla as [Hloc Hau].
    apply in_flat_map in Hy as (u & Hu & Hy).
    apply In_filter_has_use in Hy as [Hy Hhu].
    apply types_sourced_by_iff in Hu. apply accessors_of_iff in Hy.
    exact (field_used_local_source _ _ _ Hc u c f from y Hcons Hu Hloc Hau Hy
             Hhu).
Qed.

(* [get_fields_of_constructors] of the closures [cl]. *)
Lemma gfoc_spec (cl : list node) (f : field) (use : U.field_use) :
  (f, use) ∈ U.get_fields_of_constructors F T is_local cl ->
  is_function_slot f = false
  ∧ match use with
    | U.Use_unknown => ∃ c : node, c ∈ cl ∧ field_used_top ctx c f = true
    | U.Use_known flow_to =>
      flow_to <> []
      ∧ (∀ c : node, c ∈ cl -> field_used_top ctx c f = false)
      ∧ ∀ y : node,
          y ∈ flow_to <-> ∃ c : node, c ∈ cl ∧ y ∈ field_used_as ctx c f
    end.
Proof.
  unfold U.get_fields_of_constructors. intros Hin.
  apply URP.sort_fields_in, in_flat_map in Hin as (f0 & Hf0 & Hin).
  apply (proj1 (In_dedup_fields _ _)), in_flat_map in Hf0
    as ([[b f1] x] & _ & Hf1).
  destruct (mem_node b cl && negb (is_function_slot f1)) eqn:Hb;
    [ | destruct Hf1 ].
  destruct Hf1 as [<- | []]. apply andb_true_iff in Hb as [_ Hfs].
  apply negb_true_iff in Hfs.
  destruct (existsb (fun x => U.field_used_top F T is_local x f1) cl)
    eqn:Htop.
  - destruct Hin as [Heq | []]. injection Heq as <- <-.
    split; [ exact Hfs | ].
    apply existsb_exists in Htop as (c & Hc & Htop). exists c.
    rewrite <- field_used_top_agree. auto.
  - destruct (Keyed.dedup node_eqb
                (flat_map (fun x => U.field_used_as F T is_local x f1) cl))
      as [ | y0 ys] eqn:Hl; [ destruct Hin | ].
    destruct Hin as [Heq | []]. injection Heq as <- <-.
    split; [ exact Hfs | split; [ discriminate | split ] ].
    + intros c Hc. rewrite <- field_used_top_agree.
      apply not_true_iff_false. intros H. apply not_true_iff_false in Htop.
      apply Htop. apply existsb_exists. exists c. auto.
    + intros y. rewrite <- Hl. split.
      * intros Hy. apply URP.dedup_in, in_flat_map in Hy as (c & Hc & Hy).
        exists c. split; [ exact Hc | apply field_used_as_agree; exact Hy ].
      * intros (c & Hc & Hy). apply URP.dedup_in_r, in_flat_map.
        exists c. split; [ exact Hc | apply field_used_as_agree; exact Hy ].
Qed.

(* A field of it is used by a closure of [cl]. *)
Lemma gfoc_used (cl : list node) (f : field) (use : U.field_use) :
  (f, use) ∈ U.get_fields_of_constructors F T is_local cl ->
  ∃ c : node, c ∈ cl ∧ s_field_used sol c f = true.
Proof.
  intros Hin. destruct (gfoc_spec cl f use Hin) as [_ Hu].
  destruct use as [ | flow_to].
  - destruct Hu as (c & Hc & Htop). exists c.
    split; [ exact Hc | exact (field_used_top_used c f Htop) ].
  - destruct Hu as (Hne & _ & Hys).
    destruct flow_to as [ | y ys]; [ contradiction | ].
    destruct (proj1 (Hys y) (or_introl eq_refl)) as (c & Hc & Hy).
    exists c. split; [ exact Hc | exact (field_used_as_used c y f Hy) ].
Qed.

(* It reads the closures given as a set. *)
Lemma gfoc_ext (cl cl' : list node) (f : field) (use : U.field_use) :
  (∀ c : node, c ∈ cl <-> c ∈ cl') ->
  (f, use) ∈ U.get_fields_of_constructors F T is_local cl ->
  ∃ use' : U.field_use,
    (f, use') ∈ U.get_fields_of_constructors F T is_local cl'.
Proof.
  intros Hcl Hin.
  assert (Hmem : ∀ b, mem_node b cl = mem_node b cl').
  { intros b. apply Bool.eq_iff_eq_true. rewrite !mem_node_In. apply Hcl. }
  unfold U.get_fields_of_constructors in Hin |- *.
  apply URP.sort_fields_in, in_flat_map in Hin as (f0 & Hf0 & Hin).
  assert (Hkeys : ∀ t : node * field * node,
            (let '(base, f, _) := t in
             if mem_node base cl && negb (is_function_slot f) then [f]
             else [])
            = (let '(base, f, _) := t in
               if mem_node base cl' && negb (is_function_slot f) then [f]
               else [])).
  { intros [[b f1] x]. rewrite Hmem. reflexivity. }
  rewrite (flat_map_ext _ _ Hkeys) in Hf0.
  assert (Htop : existsb (fun x => U.field_used_top F T is_local x f0) cl
                 = existsb (fun x => U.field_used_top F T is_local x f0) cl').
  { apply Bool.eq_iff_eq_true. rewrite !existsb_exists.
    split; intros (c & Hc & H); exists c; split; auto; apply Hcl; exact Hc. }
  destruct (existsb (fun x => U.field_used_top F T is_local x f0) cl)
    eqn:Ht.
  - destruct Hin as [Heq | []]. injection Heq as -> <-.
    exists U.Use_unknown. apply URP.sort_fields_in_r, in_flat_map.
    exists f. split; [ exact Hf0 | ]. rewrite <- Htop. left. reflexivity.
  - destruct (Keyed.dedup node_eqb
                (flat_map (fun x => U.field_used_as F T is_local x f0) cl))
      as [ | y0 ys] eqn:Hl; [ destruct Hin | ].
    destruct Hin as [Heq | []]. injection Heq as -> <-.
    assert (Hy0 : y0 ∈ flat_map (fun x => U.field_used_as F T is_local x f)
                         cl').
    { assert (H0 : y0 ∈ Keyed.dedup node_eqb
                          (flat_map (fun x => U.field_used_as F T is_local x f)
                             cl))
        by (rewrite Hl; left; reflexivity).
      apply URP.dedup_in, in_flat_map in H0 as (c & Hc & H0).
      apply in_flat_map. exists c. split; [ apply Hcl; exact Hc | exact H0 ]. }
    destruct (Keyed.dedup node_eqb
                (flat_map (fun x => U.field_used_as F T is_local x f) cl'))
      as [ | y1 ys'] eqn:Hl'.
    { apply URP.dedup_in_r in Hy0. rewrite Hl' in Hy0. destruct Hy0. }
    exists (U.Use_known (y1 :: ys')). apply URP.sort_fields_in_r, in_flat_map.
    exists f. split; [ exact Hf0 | ]. rewrite <- Htop, Hl'. left. reflexivity.
Qed.

(* The metadata of a leaf of a value slot of the set holds where the
   closures of [cl] hold the slot. *)
Lemma gfoc_metadata_at (cl : list node) (a from : node) (f : field)
    (use : U.field_use) :
  (∀ c : node, c ∈ cl -> g_constructor G c f from) -> a ∈ cl ->
  (f, use) ∈ U.get_fields_of_constructors F T is_local cl ->
  metadata_at sol (pattern_metadata ctx (get_single_field_source ctx a f) use)
    from.
Proof.
  intros Hcl Ha Hin. pose proof (least_closed_tables is_local F T Hleast) as Hc.
  pose proof (get_single_field_source_spec ctx a f) as Hs.
  cbn [plain_context rc_tables rc_facts] in Hs.
  destruct (gfoc_spec cl f use Hin) as [_ Hu].
  unfold pattern_metadata.
  destruct (get_single_field_source ctx a f) as [ | s | ].
  - intros b Hb Hhb. exfalso. destruct (Hs from (Hcl a Ha)) as [Hnas Hno].
    destruct Hb as (_ & [Has | Hsrc] & _); [ congruence | ].
    exact (Hno b Hsrc Hhb).
  - intros b Hb Hhb. cbn [describes].
    destruct (Hs from (Hcl a Ha)) as [Hnas Hone].
    destruct Hb as (_ & [Has | Hsrc] & _); [ congruence | ].
    exact (Hone b Hsrc Hhb).
  - destruct use as [ | flow_to].
    + destruct Hu as (c & Hcin & Htop).
      pose proof (field_used_top_any_usage is_local F T Hleast sets c from f
                    Htop (Hcl c Hcin)) as Hafrom.
      intros b Hb _. destruct Hb as (_ & _ & _ & Hau & _).
      cbn [describes]. exact (Hau Hafrom).
    + destruct Hu as (_ & Hnot & Hys).
      intros b Hb Hhb. cbn [describes].
      destruct (s_any_usage sol b) eqn:Hab; [ left; reflexivity | right ].
      intros z Hz. apply get_direct_usages_iff in Hz as (y & Hy & Hyz & Hhz).
      destruct (proj1 (Hys y) Hy) as (c & Hcin & Hyc).
      destruct (field_used_as_alias is_local F T Hleast sets c from y f Hyc
                  (Hcl c Hcin) (Hnot c Hcin)) as (Hhy & Hnay & Halias).
      destruct Hb as (_ & _ & _ & Hau_n & Hus_n).
      assert (Hnaf : s_any_usage sol from = false).
      { apply not_true_iff_false. intros H. rewrite (Hau_n H) in Hab.
        discriminate Hab. }
      pose proof (usages_alias _ _ _ Hc y from z Hyz Hnay Halias Hnaf)
        as Hfz.
      pose proof (has_usage_alias _ _ _ Hc y from Hhy Halias) as Hhf.
      destruct (Hus_n Hhf z Hfz) as [Haz | Haz];
        [ split; assumption | exfalso; exact (bool_both _ Haz Hab) ].
Qed.

(* The level of a value slot unboxed in turn. *)
Lemma gfoc_level (dominated : list (node * node)) (to_unbox : list node)
    (e : expr) (cl : list node) (a from s : node) (f : field)
    (flow_to : list node) :
  (∀ c : node, c ∈ cl -> g_constructor G c f from) -> a ∈ cl ->
  s_has_usage sol from = true ->
  get_single_field_source ctx a f = Field_one_source s ->
  (f, U.Use_known flow_to) ∈ U.get_fields_of_constructors F T is_local cl ->
  forallb (U.has_to_be_unboxed dominated to_unbox) flow_to = true ->
  level_ok F T dominated to_unbox e from s (get_direct_usages ctx flow_to).
Proof.
  intros Hcl Ha Hhf Hsrc Hin Hall.
  pose proof (least_closed_tables is_local F T Hleast) as Hc.
  pose proof (get_single_field_source_spec ctx a f) as Hs.
  rewrite Hsrc in Hs. cbn [plain_context rc_tables rc_facts] in Hs.
  destruct (Hs from (Hcl a Ha)) as [Hnas Hone].
  destruct (gfoc_spec cl f _ Hin) as (_ & _ & Hnot & Hys).
  split; [ | split; [ exact Hhf | split; [ | split ] ] ].
  - intros b Hb Hhb. destruct Hb as (_ & [Has | Hsrc'] & _);
      [ congruence | exact (Hone b Hsrc' Hhb) ].
  - destruct (s_any_usage sol from) eqn:Haf; [ left; reflexivity | right ].
    intros z Hz. apply get_direct_usages_iff in Hz as (y & Hy & Hyz & _).
    destruct (proj1 (Hys y) Hy) as (c & Hcin & Hyc).
    destruct (field_used_as_alias is_local F T Hleast sets c from y f Hyc
                (Hcl c Hcin) (Hnot c Hcin)) as (_ & Hnay & Halias).
    exact (usages_alias _ _ _ Hc y from z Hyz Hnay Halias Haf).
  - intros z Hz. apply get_direct_usages_iff in Hz as (_ & _ & _ & Hhz).
    exact Hhz.
  - intros z Hz. apply get_direct_usages_iff in Hz as (y & Hy & Hyz & _).
    rewrite forallb_forall in Hall.
    destruct (unboxed_has F T dominated to_unbox e y (Hall y Hy))
      as (fs & Hfs).
    exists y, fs. split; [ exact Hfs | exact Hyz ].
Qed.

End Constructor_fields.

(* What the leaves of the closure types ask of a representation, of the
   closures [cl] of its set: some field of it is read from them, if it has
   one, so that the classification of the fields read is not empty; and a
   field unboxed in turn, read into [flow_to], is read into names that
   the analysis unboxes, with the fields that it reads from their uses
   ([mk_shape]), under the premises of the unboxed result types. *)
Definition repr_leaves_ok (is_local : field -> bool) (F : facts) (T : tables)
    (cm : finite_map variable) (cl : list node) (fields : U.unboxed_fields)
    : Prop :=
  (fields <> [] ->
   ∃ f : field,
     f ∈ map fst fields
     ∧ Keyed.is_bound field_eqb f
         (U.get_fields_of_constructors F T is_local cl)
       = true)
  ∧ ∀ (f : field) (nested : U.unboxed_fields) (flow_to : list node),
      (f, U.Unboxed nested) ∈ fields ->
      (f, U.Use_known flow_to)
        ∈ U.get_fields_of_constructors F T is_local cl ->
      ∃ (dominated : list (node * node)) (to_unbox : list node) (e : expr),
        cm = U.bound_code_my_closures e
        ∧ block_fields_of_one_kind (graph_of_facts F)
        ∧ UCS.check_unboxed_uses F T
            (fst (U.unit_unboxed_fields F T dominated to_unbox e))
          = true
        ∧ forallb (U.has_to_be_unboxed dominated to_unbox) flow_to = true
        ∧ mk_shape F T dominated to_unbox e
            (get_direct_usages (plain_context is_local F T []) flow_to)
            nested.

(* The same of the representation of each closure of a set. *)
Definition reprs_leaves_ok (is_local : field -> bool) (F : facts)
    (T : tables) (cm : finite_map variable)
    (reprs : list (node * U.closure_repr)) : Prop :=
  ∀ (fdecls : list (function_slot * code_id)) (sites : function_slot -> node)
    (slot : function_slot) (id : code_id) (r : U.closure_repr)
    (cl : list node),
    lookup slot fdecls = Some id -> set_sites (graph_of_facts F) fdecls sites ->
    Keyed.lookup node_eqb (sites slot) reprs = Some r ->
    (∀ b : node,
       b ∈ cl <-> ∃ g : function_slot, is_bound g fdecls = true ∧ b = sites g)
    -> repr_leaves_ok is_local F T cm cl (U.cr_fields r).

(* A representation with no field asks nothing. *)
Lemma reprs_leaves_ok_of_no_slots (is_local : field -> bool) (F : facts)
    (T : tables) (cm : finite_map variable)
    (reprs : list (node * U.closure_repr)) :
  reprs_without_slots reprs -> reprs_leaves_ok is_local F T cm reprs.
Proof.
  intros Hno fdecls sites slot id r cl _ _ Hlr _.
  rewrite (Hno (sites slot) r Hlr).
  split; [ intros H; contradiction | intros f nested flow_to [] ].
Qed.

(* The case of a field in [changed_leaves], for a classification [fg]. *)
Definition changed_field_leaves (ctx : rewrite_context)
    (cm : finite_map variable) (source : node)
    (reads : list (field * U.field_use)) (fg : bool)
    (p : field * U.unboxed_field) : list unboxed_leaf :=
  let '(f, u) := p in
  match Keyed.lookup field_eqb f reads with
  | None => forgotten_leaves f u
  | Some use =>
    if fg then forgotten_leaves f u
    else
      let source_f := get_single_field_source ctx source f in
      match u with
      | U.Not_unboxed _ =>
        [([f], U.field_kind f, Some (pattern_metadata ctx source_f use))]
      | U.Unboxed _ =>
        match use, source_f with
        | U.Use_known flow_to, Field_one_source s =>
          map (fun l => let '(p, k, m) := l in (f :: p, k, m))
            (unboxed_leaves ctx cm (U.field_kind f)
               (get_direct_usages ctx flow_to) s u)
        | _, _ => forgotten_leaves f u
        end
      end
  end.

Lemma changed_leaves_eq (ctx : rewrite_context) (cm : finite_map variable)
    (source : node) (reads : list (field * U.field_use))
    (fields : U.unboxed_fields) :
  changed_leaves ctx cm source reads fields
  = match
      classify_field_map
        (filter (fun f => Keyed.is_bound field_eqb f reads) (map fst fields))
    with
    | Class_empty => []
    | cls =>
      flat_map (changed_field_leaves ctx cm source reads (forgets_class cls))
        fields
    end.
Proof. unfold changed_leaves. destruct (classify_field_map _); reflexivity. Qed.

(* Its leaves are those of the fields, in order. *)
Lemma changed_field_leaves_paths (ctx : rewrite_context)
    (cm : finite_map variable) (source : node)
    (reads : list (field * U.field_use)) (fg : bool) :
  ∀ fields : U.unboxed_fields,
    map (fun l => let '(p, k, _) := l in (p, k))
      (flat_map (changed_field_leaves ctx cm source reads fg) fields)
    = unboxed_field_paths Value (U.Unboxed fields).
Proof.
  induction fields as [ | [f u] fields IH]; [ reflexivity | ].
  change (unboxed_field_paths Value (U.Unboxed ((f, u) :: fields)))
    with (map (fun pk => (f :: fst pk, snd pk))
            (unboxed_field_paths (U.field_kind f) u)
          ++ unboxed_field_paths Value (U.Unboxed fields)).
  change (flat_map (changed_field_leaves ctx cm source reads fg)
            ((f, u) :: fields))
    with (changed_field_leaves ctx cm source reads fg (f, u)
          ++ flat_map (changed_field_leaves ctx cm source reads fg) fields).
  rewrite map_app. f_equal; [ | exact IH ].
  assert (Hforgot : map (fun l => let '(p, k, _) := l in (p, k))
                      (forgotten_leaves f u)
                    = map (fun pk => (f :: fst pk, snd pk))
                        (unboxed_field_paths (U.field_kind f) u)).
  { unfold forgotten_leaves. rewrite map_map. reflexivity. }
  unfold changed_field_leaves.
  destruct (Keyed.lookup field_eqb f reads) as [use | ]; [ | exact Hforgot ].
  destruct fg; [ exact Hforgot | ]. cbv zeta.
  destruct u as [v | nested]; [ reflexivity | ].
  destruct use as [ | flow_to]; [ exact Hforgot | ].
  destruct (get_single_field_source ctx source f) as [ | s | ];
    try exact Hforgot.
  rewrite map_map.
  rewrite <- (unboxed_leaves_paths ctx cm (U.Unboxed nested) (U.field_kind f)
                (get_direct_usages ctx flow_to) s).
  rewrite map_map. apply map_ext. intros [[p k] m]. reflexivity.
Qed.

(* ======================================================================== *)
(* Closures whose representation changes, for every closure                 *)
(* ======================================================================== *)

(* The relation of fields and of value slots, for a weaker relation of
   what they hold. *)
Lemma fields_rebuilt_impl (P Q : nat -> value -> value -> Prop) :
  (∀ (i : nat) (x x' : value), P i x x' -> Q i x x') ->
  ∀ (fields fields' : list value) (k : nat),
    fields_rebuilt P k fields fields' -> fields_rebuilt Q k fields fields'.
Proof.
  intros Hpq fields. induction fields as [ | x fields IH];
    intros [ | x' fields'] k H; cbn [fields_rebuilt] in H |- *;
    try contradiction; [ exact I | ].
  destruct H as [H1 H2]. split; [ exact (Hpq k x x' H1) | exact (IH _ _ H2) ].
Qed.

Lemma for_all_bindings_impl {A : Type} (P Q : positive -> A -> Prop)
    (m : finite_map A) :
  (∀ (k : positive) (a : A), P k a -> Q k a) ->
  for_all_bindings P m -> for_all_bindings Q m.
Proof.
  intros Hpq H. apply for_all_bindings_lookup. intros k a Hl.
  exact (Hpq k a (proj1 (for_all_bindings_lookup _ _ _) H k a Hl)).
Qed.

(* [rebuilt_changed], one level at a time: it holds one level down of
   what it relates ([rebuilt_changed_unfold]), and of what it relates one
   level down ([rebuilt_changed_fold]). *)
Section Rebuilt_changed_facts.

Variable G : graph.
Variable sol : solution.
Variable reprs : list (node * U.closure_repr).

Local Abbreviation RC := (rebuilt_changed G sol reprs).

Lemma allocation_repr_source (a : node) :
  s_has_source sol a = true ->
  allocation_repr sol reprs a = Keyed.lookup node_eqb a reprs.
Proof. intros H. unfold allocation_repr. rewrite H. reflexivity. Qed.

Lemma field_rebuilt_impl (R R' : value -> node -> value -> Prop) (a : node)
    (i : nat) (x x' : value) :
  (∀ (v : value) (n : node) (v' : value), R v n v' -> R' v n v') ->
  field_rebuilt G sol R a i x x' -> field_rebuilt G sol R' a i x x'.
Proof.
  intros HR (from & Hcons & Hused & Hunused). exists from.
  split; [ exact Hcons | split; [ | exact Hunused ] ].
  intros Hfu. destruct (Hused Hfu) as [Hhu Hr]. split; [ exact Hhu | ].
  exact (HR _ _ _ Hr).
Qed.

Lemma value_slot_rebuilt_impl (R R' : value -> node -> value -> Prop)
    (fdecls : list (function_slot * code_id)) (sites : function_slot -> node)
    (vs' : list (value_slot * value)) (w : value_slot) (x : value) :
  (∀ (v : value) (n : node) (v' : value), R v n v' -> R' v n v') ->
  value_slot_rebuilt G sol R fdecls sites vs' w x ->
  value_slot_rebuilt G sol R' fdecls sites vs' w x.
Proof.
  intros HR H f id Hl Hfu.
  destruct (H f id Hl Hfu) as (from & x' & H1 & H2 & H3 & H4 & H5).
  exists from, x'. repeat (split; [ assumption | ]). exact (HR _ _ _ H5).
Qed.

Lemma step_impl (R R' : value -> node -> value -> Prop) (v : value)
    (n : node) (v' : value) :
  (∀ (v : value) (n : node) (v' : value), R v n v' -> R' v n v') ->
  rebuilt_changed_step G sol reprs R v n v' ->
  rebuilt_changed_step G sol reprs R' v n v'.
Proof.
  intros HR. destruct v; cbn [rebuilt_changed_step]; try (intros H; exact H).
  - intros (sites & vs' & H1 & H2 & H3 & H4). exists sites, vs'.
    split; [ exact H1 | split; [ exact H2 | split; [ | exact H4 ] ] ].
    refine (for_all_bindings_impl _ _ _ _ H3).
    intros w x Hw. exact (value_slot_rebuilt_impl R R' _ sites vs' w x HR Hw).
  - intros (a & fields' & H1 & H2 & H3 & H4). exists a, fields'.
    split; [ exact H1 | split; [ exact H2 | split; [ exact H3 | ] ] ].
    exact (fields_rebuilt_impl _ _
             (fun i x x' => field_rebuilt_impl R R' a i x x' HR) _ _ _ H4).
Qed.

Lemma rebuilt_changed_unfold (v : value) (n : node) (v' : value) :
  RC v n v' -> rebuilt_changed_step G sol reprs RC v n v'.
Proof.
  intros (R & HR & Hv). apply (step_impl R); [ | exact (HR _ _ _ Hv) ].
  intros x m x' Hx. exists R. split; [ exact HR | exact Hx ].
Qed.

Lemma rebuilt_changed_fold (v : value) (n : node) (v' : value) :
  rebuilt_changed_step G sol reprs RC v n v' -> RC v n v'.
Proof.
  intros H.
  exists (fun x m x' => RC x m x' ∨ (x = v ∧ m = n ∧ x' = v')).
  split; [ | right; auto ].
  intros x m x' [Hx | (-> & -> & ->)];
    apply (step_impl RC); try (intros y k y' Hy; left; exact Hy).
  - exact (rebuilt_changed_unfold x m x' Hx).
  - exact H.
Qed.

Lemma rebuilt_changed_of_closed (R : value -> node -> value -> Prop)
    (v : value) (n : node) (v' : value) :
  rebuilt_changed_closed G sol reprs R -> R v n v' -> RC v n v'.
Proof. intros HR Hv. exists R. split; [ exact HR | exact Hv ]. Qed.

Lemma rebuilt_changed_kind (v : value) (n : node) (v' : value) :
  RC v n v' -> kind_of_value v' = kind_of_value v.
Proof.
  intros H. apply rebuilt_changed_unfold in H.
  destruct v; cbn [rebuilt_changed_step] in H; try contradiction.
  - destruct H as [_ ->]. reflexivity.
  - destruct H as (sites & vs' & _ & _ & _ & H).
    destruct (allocation_repr sol reprs (sites slot)) as [r | ].
    + destruct H as (d & a & b & _ & -> & _). reflexivity.
    + subst v'. reflexivity.
  - destruct H as [-> _]. reflexivity.
  - destruct H as (a & fields' & _ & _ & -> & _). reflexivity.
  - destruct H as (elements' & ->). reflexivity.
  - destruct H as (a & bn & from & _ & _ & _ & _ & ->).
    destruct (s_field_used sol a (Field_boxed_number bn)); reflexivity.
  - destruct H as (closure' & args' & ->). reflexivity.
Qed.

Lemma field_rebuilt_kind_rc (a : node) (i : nat) (field field' : value) :
  field_rebuilt G sol RC a i field field' ->
  kind_of_value field' = kind_of_value field.
Proof.
  intros (from & _ & Hused & Hunused).
  destruct (s_field_used sol a (Field_block i (kind_of_value field)))
    eqn:Hfu.
  - exact (rebuilt_changed_kind field from field' (proj2 (Hused eq_refl))).
  - rewrite (Hunused eq_refl). reflexivity.
Qed.

Lemma fields_rebuilt_kinds_rc (a : node) (k : nat)
    (fields fields' : list value) :
  fields_rebuilt (field_rebuilt G sol RC a) k fields fields' ->
  map kind_of_value fields' = map kind_of_value fields.
Proof.
  revert k fields'. induction fields as [ | field fields IH];
    intros k [ | field' fields'] H; cbn [fields_rebuilt] in H;
    try contradiction; [ reflexivity | ].
  destruct H as [Hfield Hfields]. cbn [map].
  rewrite (field_rebuilt_kind_rc a k field field' Hfield),
    (IH (S k) fields' Hfields).
  reflexivity.
Qed.

(* What the first run has where the third has a block. *)
Lemma rc_block_inv (w : value) (n : node) (tag : Z) (fields' : list value) :
  RC w n (Value_block tag fields') ->
  ∃ (fields : list value) (a : node),
    w = Value_block tag fields ∧ may_come_from sol a n
    ∧ s_has_source sol a = true
    ∧ fields_rebuilt (field_rebuilt G sol RC a) 0 fields fields'.
Proof.
  intros H. apply rebuilt_changed_unfold in H.
  destruct w as [c | code vs | slot decls vs | s | tag0 fields0 | elements
                | c | l | callee args arity];
    cbn [rebuilt_changed_step] in H; try contradiction.
  - destruct H as [_ H]. discriminate H.
  - destruct H as (sites & vs' & _ & _ & _ & H).
    destruct (allocation_repr sol reprs (sites slot)) as [r | ].
    + destruct H as (d & a & b & _ & H & _). discriminate H.
    + discriminate H.
  - destruct H as [H _]. discriminate H.
  - destruct H as (a & fields1 & Hm & Hh & Heq & Hf).
    injection Heq as -> ->. exists fields0, a. auto.
  - destruct H as (elements' & H). discriminate H.
  - destruct H as (a & bn & from & _ & _ & _ & _ & H).
    destruct (s_field_used sol a (Field_boxed_number bn)); discriminate H.
  - destruct H as (closure' & args' & H). discriminate H.
Qed.

(* What the first run has where the third has a boxed number. *)
Lemma rc_boxed_inv (w : value) (n : node) (c : const) :
  RC w n (Value_boxed_number c) -> w = Value_boxed_number c.
Proof.
  intros H. apply rebuilt_changed_unfold in H.
  destruct w as [c0 | code vs | slot decls vs | s | tag0 fields0 | elements
                | c0 | l | callee args arity];
    cbn [rebuilt_changed_step] in H; try contradiction.
  - destruct H as [_ H]. discriminate H.
  - destruct H as (sites & vs' & _ & _ & _ & H).
    destruct (allocation_repr sol reprs (sites slot)) as [r | ].
    + destruct H as (d & a & b & _ & H & _). discriminate H.
    + discriminate H.
  - destruct H as [H _]. discriminate H.
  - destruct H as (a & fields1 & _ & _ & H & _). discriminate H.
  - destruct H as (elements' & H). discriminate H.
  - destruct H as (a & bn & from & _ & _ & _ & _ & H).
    destruct (s_field_used sol a (Field_boxed_number bn));
      [ symmetry; exact H | discriminate H ].
  - destruct H as (closure' & args' & H). discriminate H.
Qed.

End Rebuilt_changed_facts.

(* The lemmas above for any relation [RC] that holds one level down of
   what it relates as [rebuilt_static_changed_step] says: [rebuilt_changed]
   ([rebuilt_changed_static_closed]) and [rebuilt_static_changed]
   ([rebuilt_static_changed_unfold]). *)
Section Rebuilt_with.

Variable G : graph.
Variable sol : solution.
Variable reprs : list (node * U.closure_repr).

Lemma static_step_impl (R R' : value -> node -> value -> Prop) (v : value)
    (n : node) (v' : value) :
  (∀ (v : value) (n : node) (v' : value), R v n v' -> R' v n v') ->
  rebuilt_static_changed_step G sol reprs R v n v' ->
  rebuilt_static_changed_step G sol reprs R' v n v'.
Proof.
  intros HR. destruct v; cbn [rebuilt_static_changed_step];
    try (intros H; exact H);
    exact (step_impl G sol reprs R R' _ n v' HR).
Qed.

Lemma static_step_of_changed (R : value -> node -> value -> Prop)
    (v : value) (n : node) (v' : value) :
  rebuilt_changed_step G sol reprs R v n v' ->
  rebuilt_static_changed_step G sol reprs R v n v'.
Proof.
  destruct v; cbn [rebuilt_static_changed_step]; try (intros H; exact H).
  cbn [rebuilt_changed_step]. intros (H1 & H2 & H3 & _). auto.
Qed.

Lemma rebuilt_changed_static_closed :
  ∀ (v : value) (n : node) (v' : value),
    rebuilt_changed G sol reprs v n v' ->
    rebuilt_static_changed_step G sol reprs (rebuilt_changed G sol reprs) v n
      v'.
Proof.
  intros v n v' H. apply static_step_of_changed.
  exact (rebuilt_changed_unfold G sol reprs v n v' H).
Qed.

Local Abbreviation RS := (rebuilt_static_changed G sol reprs).

Lemma rebuilt_static_changed_unfold (v : value) (n : node) (v' : value) :
  RS v n v' -> rebuilt_static_changed_step G sol reprs RS v n v'.
Proof.
  intros (R & HR & Hv). apply (static_step_impl R); [ | exact (HR _ _ _ Hv) ].
  intros x m x' Hx. exists R. split; [ exact HR | exact Hx ].
Qed.

Lemma rebuilt_static_changed_fold (v : value) (n : node) (v' : value) :
  rebuilt_static_changed_step G sol reprs RS v n v' -> RS v n v'.
Proof.
  intros H.
  exists (fun x m x' => RS x m x' ∨ (x = v ∧ m = n ∧ x' = v')).
  split; [ | right; auto ].
  intros x m x' [Hx | (-> & -> & ->)];
    apply (static_step_impl RS); try (intros y k y' Hy; left; exact Hy).
  - exact (rebuilt_static_changed_unfold x m x' Hx).
  - exact H.
Qed.

Lemma rebuilt_static_changed_of_closed (R : value -> node -> value -> Prop)
    (v : value) (n : node) (v' : value) :
  rebuilt_static_changed_closed G sol reprs R -> R v n v' -> RS v n v'.
Proof. intros HR Hv. exists R. split; [ exact HR | exact Hv ]. Qed.

(* [rebuilt_changed] relates no more than [rebuilt_static_changed]. *)
Lemma rebuilt_static_of_changed (v : value) (n : node) (v' : value) :
  rebuilt_changed G sol reprs v n v' -> RS v n v'.
Proof.
  apply rebuilt_static_changed_of_closed. exact rebuilt_changed_static_closed.
Qed.

Variable RC : value -> node -> value -> Prop.
Hypothesis HRC : ∀ (v : value) (n : node) (v' : value),
  RC v n v' -> rebuilt_static_changed_step G sol reprs RC v n v'.

Lemma rw_kind (v : value) (n : node) (v' : value) :
  RC v n v' -> kind_of_value v' = kind_of_value v.
Proof.
  intros H. apply HRC in H.
  destruct v; cbn [rebuilt_static_changed_step rebuilt_changed_step] in H;
    try contradiction.
  - destruct H as [_ ->]. reflexivity.
  - destruct H as (sites & vs' & _ & _ & _ & H).
    destruct (allocation_repr sol reprs (sites slot)) as [r | ].
    + destruct H as (d & a & b & _ & -> & _). reflexivity.
    + subst v'. reflexivity.
  - destruct H as [-> _]. reflexivity.
  - destruct H as (a & fields' & _ & _ & -> & _). reflexivity.
  - destruct H as (elements' & ->). reflexivity.
  - destruct H as (a & bn & from & _ & _ & _ & _ & ->).
    destruct (s_field_used sol a (Field_boxed_number bn)); reflexivity.
  - destruct H as (closure' & args' & ->). reflexivity.
Qed.

Lemma field_rebuilt_kind_rw (a : node) (i : nat) (field field' : value) :
  field_rebuilt G sol RC a i field field' ->
  kind_of_value field' = kind_of_value field.
Proof.
  intros (from & _ & Hused & Hunused).
  destruct (s_field_used sol a (Field_block i (kind_of_value field)))
    eqn:Hfu.
  - exact (rw_kind field from field' (proj2 (Hused eq_refl))).
  - rewrite (Hunused eq_refl). reflexivity.
Qed.

Lemma fields_rebuilt_kinds_rw (a : node) (k : nat)
    (fields fields' : list value) :
  fields_rebuilt (field_rebuilt G sol RC a) k fields fields' ->
  map kind_of_value fields' = map kind_of_value fields.
Proof.
  revert k fields'. induction fields as [ | field fields IH];
    intros k [ | field' fields'] H; cbn [fields_rebuilt] in H;
    try contradiction; [ reflexivity | ].
  destruct H as [Hfield Hfields]. cbn [map].
  rewrite (field_rebuilt_kind_rw a k field field' Hfield),
    (IH (S k) fields' Hfields).
  reflexivity.
Qed.

(* What the first run has where the third has a block. *)
Lemma rw_block_inv (w : value) (n : node) (tag : Z) (fields' : list value) :
  RC w n (Value_block tag fields') ->
  ∃ (fields : list value) (a : node),
    w = Value_block tag fields ∧ may_come_from sol a n
    ∧ s_has_source sol a = true
    ∧ fields_rebuilt (field_rebuilt G sol RC a) 0 fields fields'.
Proof.
  intros H. apply HRC in H.
  destruct w as [c | code vs | slot decls vs | s | tag0 fields0 | elements
                | c | l | callee args arity];
    cbn [rebuilt_static_changed_step rebuilt_changed_step] in H;
    try contradiction.
  - destruct H as [_ H]. discriminate H.
  - destruct H as (sites & vs' & _ & _ & _ & H).
    destruct (allocation_repr sol reprs (sites slot)) as [r | ].
    + destruct H as (d & a & b & _ & H & _). discriminate H.
    + discriminate H.
  - destruct H as [H _]. discriminate H.
  - destruct H as (a & fields1 & Hm & Hh & Heq & Hf).
    injection Heq as -> ->. exists fields0, a. auto.
  - destruct H as (elements' & H). discriminate H.
  - destruct H as (a & bn & from & _ & _ & _ & _ & H).
    destruct (s_field_used sol a (Field_boxed_number bn)); discriminate H.
  - destruct H as (closure' & args' & H). discriminate H.
Qed.

(* What the first run has where the third has a boxed number. *)
Lemma rw_boxed_inv (w : value) (n : node) (c : const) :
  RC w n (Value_boxed_number c) -> w = Value_boxed_number c.
Proof.
  intros H. apply HRC in H.
  destruct w as [c0 | code vs | slot decls vs | s | tag0 fields0 | elements
                | c0 | l | callee args arity];
    cbn [rebuilt_static_changed_step rebuilt_changed_step] in H;
    try contradiction.
  - destruct H as [_ H]. discriminate H.
  - destruct H as (sites & vs' & _ & _ & _ & H).
    destruct (allocation_repr sol reprs (sites slot)) as [r | ].
    + destruct H as (d & a & b & _ & H & _). discriminate H.
    + discriminate H.
  - destruct H as [H _]. discriminate H.
  - destruct H as (a & fields1 & _ & _ & H & _). discriminate H.
  - destruct H as (elements' & H). discriminate H.
  - destruct H as (a & bn & from & _ & _ & _ & _ & H).
    destruct (s_field_used sol a (Field_boxed_number bn));
      [ symmetry; exact H | discriminate H ].
  - destruct H as (closure' & args' & H). discriminate H.
Qed.

End Rebuilt_with.

(* The leaves of [Leaves_with], where the third run has the values that
   [RC] relates, [rebuilt_changed] or [rebuilt_static_changed]. *)
Section Leaves_changed.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Variable sets : list set_of_closures.
Variable tenv : Typing_env.t.
Variables statics statics' : static_env.
Variables valuation valuation' : env.
Variable loose : bool.
Variable dominated : list (node * node).
Variable to_unbox : list node.
Variable e : expr.
Variable reprs : list (node * U.closure_repr).

Local Abbreviation ctx := (plain_context is_local F T sets).
Local Abbreviation G := (graph_of_facts F).
Local Abbreviation sol := (solution_of_tables T).

Variable RC : value -> node -> value -> Prop.
Hypothesis HRC : ∀ (v : value) (n : node) (v' : value),
  RC v n v' -> rebuilt_static_changed_step G sol reprs RC v n v'.
Local Abbreviation cm := (U.bound_code_my_closures e).

Hypothesis Hleast : least_either is_local F T.
Hypothesis Hlocal : is_local_slots_only is_local.
Hypothesis Hkinds : block_fields_of_one_kind G.
Hypothesis Henv : typing_env_satisfied_strictly statics valuation tenv.
Hypothesis Hfrag : env_in_fragment_with loose valuation tenv.
Hypothesis Huses :
  UCS.check_unboxed_uses F T
    (fst (U.unit_unboxed_fields F T dominated to_unbox e))
  = true.

(* The lemmas of the section [Unboxed_sound], for its variables. *)
Local Abbreviation level_ok :=
  (FlambdaReaperTypesProofs.level_ok F T dominated to_unbox e).
Local Abbreviation mk_shape :=
  (FlambdaReaperTypesProofs.mk_shape F T dominated to_unbox e).
Local Abbreviation ty_ok :=
  (FlambdaReaperTypesProofs.ty_ok tenv statics valuation loose).
Local Abbreviation level_reads :=
  (FlambdaReaperTypesProofs.level_reads is_local F T sets dominated to_unbox
     e Huses).
Local Abbreviation level_field_used :=
  (level_field_used is_local F T dominated to_unbox
     e Hleast).
Local Abbreviation level_metadata_at :=
  (level_metadata_at is_local F T sets dominated
     to_unbox e Hleast).
Local Abbreviation nested_level :=
  (nested_level is_local F T sets dominated to_unbox
     e Hleast Hlocal).
Local Abbreviation nested_shape :=
  (FlambdaReaperTypesProofs.nested_shape is_local F T sets dominated
     to_unbox e Huses).
Local Abbreviation ty_ok_of :=
  (FlambdaReaperTypesProofs.ty_ok_of tenv statics valuation loose Hfrag).
Local Abbreviation ty_step :=
  (FlambdaReaperTypesProofs.ty_step tenv statics valuation loose Henv).
Local Abbreviation unboxed_not_local_block :=
  (FlambdaReaperTypesProofs.unboxed_not_local_block is_local Hlocal).

Variable rw : rewrite_metadata -> flambda_type -> flambda_type.
Variable rwn : flambda_kind -> flambda_type.

Hypothesis Hrwn : ∀ (k : flambda_kind) (w' : value),
  kind_of_value w' = k -> type_satisfied statics' valuation' w' (rwn k).

Hypothesis Hrw : ∀ (m : rewrite_metadata) (t : flambda_type) (v v' : value),
  type_in_fragment_with loose valuation t ->
  (∃ c : const, v = Value_const c ∧ v' = v)
  ∨ (∃ from : node, RC v from v' ∧ metadata_at sol m from) ->
  type_satisfied statics valuation v t ->
  type_satisfied statics' valuation' v' (rw m t).

Definition leaf_rewritten_rc (ty : flambda_type) (l : unboxed_leaf)
    : flambda_type :=
  let '(path, k, m) := l in
  match m with
  | None => rwn k
  | Some m => rw m (destructure_path tenv path ty)
  end.

Definition leaf_type_rel_rc (ty : flambda_type) (l : unboxed_leaf)
    (w' : value) : Prop :=
  type_satisfied statics' valuation' w' (leaf_rewritten_rc ty l).

Lemma forgotten_sound_rc (ty : flambda_type)
    (P : list (list field * flambda_kind)) (ws : list value) (w_mid : value)
    :
  Forall2 (leaf_value_rel w_mid) P ws ->
  Forall2 (leaf_type_rel_rc ty) (map (fun pk => (fst pk, snd pk, None)) P)
    ws.
Proof.
  induction 1 as [ | [p k] w' P ws [_ Hk] _ IH]; constructor; [ | exact IH ].
  exact (Hrwn k w' Hk).
Qed.

Lemma Forall2_prefix_rc (f : field) (ty : flambda_type)
    (L : list unboxed_leaf) (ws : list value) :
  Forall2 (leaf_type_rel_rc (destructure_field f (expand_head tenv ty))) L
    ws ->
  Forall2 (leaf_type_rel_rc ty)
    (map (fun l => let '(p, k, m) := l in (f :: p, k, m)) L) ws.
Proof.
  induction 1 as [ | [[p k] m] w' L ws H _ IH]; constructor; [ | exact IH ].
  destruct m; exact H.
Qed.

(* A leaf that is a field of the allocation of a level. *)
Lemma leaf_sound_rc (n b : node) (uses : list node) (f : field)
    (use : U.field_use) (w w_mid w' : value) (ty : flambda_type) :
  level_ok n b uses -> RC w n w_mid -> ty_ok w ty ->
  (f, use) ∈ U.get_fields F T uses ->
  value_at_path [f] w_mid = Some w' -> kind_of_value w' = U.field_kind f ->
  type_satisfied statics' valuation' w'
    (rw (pattern_metadata ctx (get_single_field_source ctx b f) use)
       (destructure_field f (expand_head tenv ty))).
Proof.
  intros Hl Hrv Hty Hin Hv Hk. cbn [value_at_path] in Hv.
  destruct (field_of_value f w_mid) as [w1 | ] eqn:Hfv; [ | discriminate Hv ].
  injection Hv as ->.
  destruct f as [i k | | | | | | bn | | ]; cbn [field_of_value] in Hfv;
    try discriminate Hfv.
  - destruct w_mid as [ | | | | tag fields' | | | | ]; try discriminate Hfv.
    destruct (rw_block_inv G sol reprs RC HRC w n tag fields' Hrv)
      as (fields & a & -> & Hma & Hha & Hfields).
    pose proof (proj1 Hl a Hma Hha) as ->.
    destruct (fields_rebuilt_nth _ fields fields' 0 i w' Hfields Hfv)
      as (field & Hn & Hfr).
    cbn [Nat.add] in Hfr.
    pose proof (field_rebuilt_kind_rw G sol reprs RC HRC b i field w' Hfr)
      as Hkf.
    destruct Hfr as (from & Hcons & Hused & _).
    cbn [U.field_kind] in Hk. rewrite Hkf in Hk. subst k.
    pose proof (level_field_used n b uses _ use from Hl Hma Hcons
                  (unboxed_not_local_block _ _) Hin) as Hfu.
    destruct (Hused Hfu) as [Hhu Hrv'].
    destruct (ty_step (Field_block i (kind_of_value field))
                (Value_block tag fields) field ty Hty Hn
                (fun bn H => ltac:(discriminate H))) as [Hfr1 Hsat1].
    assert (Hsat : type_satisfied statics valuation field
                     (destructure_field (Field_block i (kind_of_value field))
                        (expand_head tenv ty))).
    { destruct Hsat1 as [Hsat1 | ->]; [ exact Hsat1 | ].
      apply unknown_satisfied. reflexivity. }
    apply (Hrw _ _ field w' Hfr1); [ | exact Hsat ].
    right. exists from. split; [ exact Hrv' | ].
    exact (level_metadata_at n b uses _ use from Hl Hma Hcons
             (unboxed_not_local_block _ _) Hin).
  - destruct w_mid as [ | | | | | | c | | ]; try discriminate Hfv.
    injection Hfv as <-.
    pose proof (rw_boxed_inv G sol reprs RC HRC w n c Hrv) as ->.
    destruct (ty_step (Field_boxed_number bn) (Value_boxed_number c)
                (Value_const c) ty Hty eq_refl
                (fun bn' H => ltac:(injection H as <-; exact Hk)))
      as [Hfr1 Hsat1].
    assert (Hsat : type_satisfied statics valuation (Value_const c)
                     (destructure_field (Field_boxed_number bn)
                        (expand_head tenv ty))).
    { destruct Hsat1 as [Hsat1 | Heq]; [ exact Hsat1 | rewrite Heq ].
      apply unknown_satisfied. exact Hk. }
    apply (Hrw _ _ (Value_const c) (Value_const c) Hfr1); [ | exact Hsat ].
    left. exists c. split; reflexivity.
Qed.

(* The leaves of every level. *)
Lemma leaves_sound_rc :
  ∀ u : U.unboxed_field,
    match u with
    | U.Not_unboxed _ => True
    | U.Unboxed fields =>
      ∀ (kind : flambda_kind) (uses : list node) (b n : node)
        (w w_mid : value) (ty : flambda_type) (ws : list value),
        level_ok n b uses -> mk_shape uses fields ->
        RC w n w_mid -> ty_ok w ty ->
        Forall2 (leaf_value_rel w_mid)
          (unboxed_field_paths kind (U.Unboxed fields)) ws ->
        Forall2 (leaf_type_rel_rc ty)
          (unboxed_leaves ctx cm kind uses b (U.Unboxed fields))
          ws
    end.
Proof.
  refine (URP.unboxed_field_rec _ _ _); [ intros; exact I | ].
  intros fields IH kind uses b n w w_mid ty ws Hl Hmk Hrv Hty Hp.
  destruct Hmk as (fuel & blk & next & Hfields).
  assert (Hnested :
    ∀ (f : field) (nested : U.unboxed_fields),
      (f, U.Unboxed nested) ∈ fields ->
      ∃ (flow_to : list node) (fuel' : nat) (source : node)
        (next' : positive),
        (f, U.Use_known flow_to) ∈ U.get_fields F T uses
        ∧ forallb (U.has_to_be_unboxed dominated to_unbox) flow_to = true
        ∧ nested
          = fst (U.mk_unboxed_fields F T cm dominated to_unbox fuel' source
                   (U.get_fields F T
                      (U.add_usages_through_function_slots F T cm true
                         (U.get_direct_usages T flow_to)))
                   next')).
  { intros f nested Hin. rewrite Hfields in Hin.
    exact (mk_unboxed_fields_nested F T cm dominated to_unbox fuel blk _ next
             f nested Hin). }
  clear Hfields fuel blk next.
  cbn [unboxed_leaves unboxed_field_paths] in Hp |- *.
  rewrite (level_reads n b uses Hl).
  set (fg := forgets_class _). clearbody fg.
  revert IH Hnested ws Hp.
  induction fields as [ | [f u] fields IHl]; intros IH Hnested ws Hp.
  { inversion Hp. constructor. }
  cbn beta iota in Hp |- *.
  apply Forall2_app_inv_l in Hp as (ws1 & ws2 & Hp1 & Hp2 & ->).
  apply Forall2_app.
  2: { apply IHl; [ intros f' u' H; exact (IH f' u' (or_intror H))
                  | intros f' n' H; exact (Hnested f' n' (or_intror H))
                  | exact Hp2 ]. }
  clear IHl Hp2.
  assert (Hforgot : Forall2 (leaf_type_rel_rc ty) (forgotten_leaves f u)
                      ws1).
  { rewrite forgotten_leaves_eq.
    exact (forgotten_sound_rc ty _ ws1 w_mid Hp1). }
  destruct (Keyed.lookup field_eqb f
              (U.get_fields (rc_facts ctx) (rc_tables ctx) uses))
    as [use | ] eqn:Hlk; [ | exact Hforgot ].
  apply (keyed_lookup_in field_eqb URP.field_eqb_decides) in Hlk.
  change (U.get_fields (rc_facts ctx) (rc_tables ctx) uses)
    with (U.get_fields F T uses) in Hlk.
  destruct fg; [ exact Hforgot | ].
  destruct u as [v | nested].
  - (* a leaf *)
    cbn [unboxed_field_paths map fst snd] in Hp1.
    inversion Hp1 as [ | pk w' P ws' [Hv Hk] Hnil]; subst.
    inversion Hnil; subst.
    constructor; [ | constructor ].
    exact (leaf_sound_rc n b uses f use w w_mid w' ty Hl Hrv Hty Hlk Hv Hk).
  - (* a field unboxed in turn *)
    destruct use as [ | flow_to]; [ exact Hforgot | ].
    destruct (get_single_field_source ctx b f) as [ | s | ] eqn:Hsrc;
      try exact Hforgot.
    destruct ws1 as [ | w0 ws1].
    { pose proof (unboxed_leaves_paths ctx cm (U.Unboxed nested)
                    (U.field_kind f) (get_direct_usages ctx flow_to) s)
        as Hstrip.
      inversion Hp1 as [Hnil | ]. symmetry in Hnil.
      apply map_eq_nil in Hnil.
      change (unboxed_field_paths (U.field_kind f) (U.Unboxed nested) = [])
        in Hnil.
      rewrite Hnil in Hstrip. apply map_eq_nil in Hstrip.
      rewrite Hstrip. constructor. }
    destruct (unboxed_field_paths (U.field_kind f) (U.Unboxed nested))
      as [ | [p0 k0] P] eqn:Hpaths; [ inversion Hp1 | ].
    pose proof (unboxed_field_paths_cons (U.field_kind f) nested p0 k0)
      as Hp0. rewrite Hpaths in Hp0. specialize (Hp0 (or_introl eq_refl)).
    inversion Hp1 as [ | pk w' P' ws' [Hv0 _] _]; subst.
    cbn [value_at_path fst] in Hv0.
    destruct (field_of_value f w_mid) as [field' | ] eqn:Hfv;
      [ | discriminate Hv0 ].
    destruct p0 as [ | f2 p0]; [ contradiction | ].
    cbn [value_at_path] in Hv0.
    destruct (field_of_value f2 field') as [x2 | ] eqn:Hf2;
      [ clear Hv0 | discriminate Hv0 ].
    destruct f as [i k | | | | | | bn | | ]; cbn [field_of_value] in Hfv;
      try discriminate Hfv.
    2: { destruct w_mid; try discriminate Hfv. injection Hfv as <-.
         destruct f2; discriminate Hf2. }
    destruct w_mid as [ | | | | tag fields' | | | | ]; try discriminate Hfv.
    destruct (rw_block_inv G sol reprs RC HRC w n tag fields' Hrv)
      as (fields0 & a & -> & Hma & Hha & Hfields0).
    pose proof (proj1 Hl a Hma Hha) as ->.
    destruct (fields_rebuilt_nth _ fields0 fields' 0 i field' Hfields0 Hfv)
      as (field & Hn & Hfr).
    cbn [Nat.add] in Hfr.
    destruct Hfr as (from & Hcons & Hused & Hunused).
    assert (Hfu : s_field_used sol b (Field_block i (kind_of_value field))
                  = true).
    { destruct (s_field_used sol b (Field_block i (kind_of_value field)))
        eqn:Hfu; [ reflexivity | ].
      rewrite (Hunused eq_refl) in Hf2. destruct f2; discriminate Hf2. }
    destruct (Hused Hfu) as [Hhf Hrv'].
    assert (Hkv : kind_of_value field = Value).
    { rewrite <- (rw_kind G sol reprs RC HRC field from field' Hrv').
      destruct field'; try (destruct f2; discriminate Hf2); reflexivity. }
    rewrite Hkv in Hcons.
    destruct (get_single_field_source_one_constructor ctx b _ s Hsrc)
      as (from_k & Hcons_k).
    pose proof (Hkinds b from_k from i k Value Hcons_k Hcons) as ->.
    destruct (Hnested _ nested (or_introl eq_refl))
      as (flow_to' & fuel' & s' & next' & Hin' & Hall & Hnested_eq).
    pose proof (get_fields_functional F T uses _ _ _ Hlk Hin') as Heq.
    injection Heq as <-.
    pose proof (IH _ (U.Unboxed nested) (or_introl eq_refl)) as IHn.
    cbn beta iota in IHn.
    rewrite <- Hpaths in Hp1.
    apply Forall2_prefix_rc.
    apply (IHn (U.field_kind (Field_block i Value))
             (get_direct_usages ctx flow_to) s from field field').
    + exact (nested_level n b uses i flow_to s from Hl Hma Hcons Hhf Hsrc
               Hlk Hall).
    + rewrite Hnested_eq. exact (nested_shape flow_to fuel' s' next' Hall).
    + exact Hrv'.
    + destruct (ty_step (Field_block i Value) (Value_block tag fields0) field
                  ty Hty Hn (fun bn H => ltac:(discriminate H)))
        as [Hfr1 Hsat1].
      apply (ty_ok_of field _ Hfr1).
      destruct Hsat1 as [Hsat1 | Heq]; [ left; exact Hsat1 | right ].
      exists Value. exact Heq.
    + exact (paths_step (Field_block i Value) (Value_block tag fields')
               field' _ _ Hfv Hp1).
Qed.

End Leaves_changed.

Section Changed_sound.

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
Variable cm : finite_map variable.
Variable reprs : list (node * U.closure_repr).

Local Abbreviation ctx := (plain_context is_local F T sets).
Local Abbreviation ctxu := (Rewrite_context F T is_local sets (map fst reprs)).
Local Abbreviation G := (graph_of_facts F).
Local Abbreviation sol := (solution_of_tables T).

(* The relation of the first run to the third: [rebuilt_changed], or
   [rebuilt_static_changed], where a symbol may change. *)
Variable RC : value -> node -> value -> Prop.
Hypothesis HRC : ∀ (v : value) (n : node) (v' : value),
  RC v n v' -> rebuilt_static_changed_step G sol reprs RC v n v'.

Hypothesis Hc : closed is_local G sol.
Hypothesis Hleast : least_either is_local F T.
Hypothesis Hlocal : is_local_slots_only is_local.
Hypothesis Hsets : sets_of_graph G sets.
Hypothesis Henv : typing_env_satisfied_strictly statics valuation tenv.
Hypothesis Hfrag : env_in_fragment_with loose valuation tenv.
Hypothesis Halloc : statics_allocated sol statics.
(* The static environment of the third run: [statics_rebuilt_changed] for
   [RC], and, for a symbol that [RC] relates whose allocation changes,
   [static_set_changed_rebuilt]. *)
Hypothesis Hst :
  ∀ (s : symbol) (allocated : statically_allocated_value),
    lookup s (static_values statics) = Some allocated ->
    s_has_usage sol (Node_symbol s) = true ->
    allocation_repr sol reprs (Node_symbol s) = None ->
    static_rebuilt_with G sol RC s allocated
      (lookup s (static_values statics')).
Hypothesis Hst_ch :
  ∀ (s : symbol) (n : node) (v' : value)
    (allocated : statically_allocated_value) (r : U.closure_repr),
    RC (Value_symbol s) n v' ->
    lookup s (static_values statics) = Some allocated ->
    allocation_repr sol reprs (Node_symbol s) = Some r ->
    static_set_changed_rebuilt G sol RC r s allocated statics statics'.
Hypothesis Hcopies : copies_valued tenv canon valuation valuation'.
Hypothesis Hwhole :
  loose = true -> static_sets_whole_unchanged sol reprs statics statics'.
Hypothesis Hreprs : reprs_of_sets G reprs.
Hypothesis Hleaves : reprs_leaves_ok is_local F T cm reprs.

(* [closure_under], with the allocations [sites] of the set and the slot
   [slot] of the closure named, what the value slots hold being related
   by [RC]. *)
Definition closure_with (sites : function_slot -> node) (slot : function_slot)
    (m : rewrite_metadata) (v v' : value) : Prop :=
  ∃ (fdecls : list (function_slot * code_id))
    (vs vs' : list (value_slot * value)),
    set_closure_pair statics statics' slot fdecls vs vs' v v'
    ∧ is_bound slot fdecls = true ∧ set_sites G fdecls sites
    ∧ for_all_bindings (value_slot_rebuilt G sol RC fdecls sites vs') vs
    ∧ describes sol m (sites slot).

(* A value that is not the closure of a set at one of its function
   slots. *)
Definition not_set_closure (v : value) : Prop :=
  ∀ (slot : function_slot) (fdecls : list (function_slot * code_id))
    (vs : list (value_slot * value)),
    v = Value_closure_of_set slot fdecls vs -> is_bound slot fdecls = false.

(* A value that is not a symbol bound to a closure whose allocation
   changes. *)
Definition not_changed_symbol (v : value) : Prop :=
  ∀ (s : symbol)
    (p : function_slot * list (function_slot * code_id)
         * list (value_slot * value)),
    v = Value_symbol s -> closure_in_set statics v = Some p ->
    allocation_repr sol reprs (Node_symbol s) = None.

(* A value of the first run and what the third has for it, where its
   allocation does not change: a constant; a value at a node, other than
   the closure of a set or a symbol of one that changes; or a closure
   rebuilt with its set. *)
Definition unchanged_ext (m : rewrite_metadata) (v v' : value) : Prop :=
  (∃ c : const, v = Value_const c ∧ v' = v)
  ∨ (∃ n : node,
       RC v n v' ∧ metadata_at sol m n ∧ not_set_closure v
       ∧ not_changed_symbol v)
  ∨ (∃ (sites : function_slot -> node) (slot : function_slot),
       closure_with sites slot m v v'
       ∧ Keyed.lookup node_eqb (sites slot) reprs = None).

(* A closure at [slot] of a set that changes its representation to [r],
   with the value slots [vs] in the first run, related to [vs_mid], and
   what the third run has for it: of a set made by a [Let], the closure
   in the new representation; of a static set, the symbol, the third run
   binding the set whole in the new representation, as
   [static_set_changed_rebuilt] says. *)
Definition changed_pair (r : U.closure_repr) (slot : function_slot)
    (fdecls : list (function_slot * code_id))
    (vs vs_mid : list (value_slot * value)) (v v' : value) : Prop :=
  (v = Value_closure_of_set slot fdecls vs
   ∧ changed_closure_rebuilt r (Value_closure_of_set slot fdecls vs_mid) v')
  ∨ ∃ (csyms : list (function_slot * symbol)) (s : symbol)
      (vs' : list (value_slot * value)),
      v = Value_symbol s ∧ v' = Value_symbol s
      ∧ lookup slot csyms = Some s
      ∧ map fst csyms = map fst fdecls
      ∧ changed_closure_rebuilt r (Value_closure_of_set slot fdecls vs_mid)
          (Value_closure_of_set (U.current_slot r)
             (U.rename_function_decls r fdecls) vs')
      ∧ ∀ (g : function_slot) (s_g : symbol),
          lookup g csyms = Some s_g ->
          lookup s_g (static_values statics)
          = Some (Static_closure_of_set g csyms fdecls vs)
          ∧ lookup s_g (static_values statics')
            = Some
                (Static_closure_of_set (U.rename_function_slot r g)
                   (rename_closure_symbols r csyms)
                   (U.rename_function_decls r fdecls) vs').

(* A closure of a set that changes, its value slots related ([vs_mid]),
   and what the third run has for it in the representation of its
   allocation. *)
Definition changed_ext (m : rewrite_metadata) (v v' : value) : Prop :=
  ∃ (slot : function_slot) (fdecls : list (function_slot * code_id))
    (vs vs_mid : list (value_slot * value)) (sites : function_slot -> node)
    (r : U.closure_repr),
    is_bound slot fdecls = true ∧ set_sites G fdecls sites
    ∧ for_all_bindings (value_slot_rebuilt G sol RC fdecls sites vs_mid) vs
    ∧ describes sol m (sites slot)
    ∧ Keyed.lookup node_eqb (sites slot) reprs = Some r
    ∧ changed_pair r slot fdecls vs vs_mid v v'.

Definition rel_u (m : rewrite_metadata) (v v' : value) : Prop :=
  unchanged_ext m v v' ∨ changed_ext m v v'.

Lemma set_closure_cases (v : value) :
  (∃ (slot : function_slot) (fdecls : list (function_slot * code_id))
     (vs : list (value_slot * value)),
     v = Value_closure_of_set slot fdecls vs ∧ is_bound slot fdecls = true)
  ∨ not_set_closure v.
Proof.
  destruct v as [c | code vs0 | slot fdecls vs | s | tag fields | elements
                | c | l | callee args arity];
    try (right; intros slot' fdecls' vs' Habs; discriminate Habs).
  destruct (is_bound slot fdecls) eqn:Hb; [ left; eauto | right ].
  intros slot' fdecls' vs' [= <- <- <-]. exact Hb.
Qed.

(* The allocation of a symbol that changes. *)
Lemma allocation_repr_some (a : node) (r : U.closure_repr) :
  allocation_repr sol reprs a = Some r ->
  s_has_source sol a = true ∧ Keyed.lookup node_eqb a reprs = Some r.
Proof.
  unfold allocation_repr. destruct (s_has_source sol a); [ | discriminate ].
  intros H. split; [ reflexivity | exact H ].
Qed.

(* A value at a node where the metadata holds. *)
Lemma rel_of_rc (m : rewrite_metadata) (n : node) (v v' : value) :
  RC v n v' -> metadata_at sol m n -> rel_u m v v'.
Proof.
  intros Hv Hat.
  destruct (set_closure_cases v) as [(slot & fdecls & vs & -> & Hb) | Hns].
  2:{ destruct v as [c | code vs0 | slot fdecls vs | s | tag fields | elements
                    | c | l | callee args arity];
        try (left; right; left; exists n;
             split; [ exact Hv | split; [ exact Hat | ] ];
             split; [ exact Hns | ];
             intros s0 p Habs; discriminate Habs).
      destruct (closure_in_set statics (Value_symbol s)) as [p | ] eqn:Hcis.
      2:{ left. right. left. exists n.
          split; [ exact Hv | split; [ exact Hat | split; [ exact Hns | ] ] ].
          intros s0 p Hs0 Hp. rewrite Hcis in Hp. discriminate Hp. }
      destruct (allocation_repr sol reprs (Node_symbol s)) as [r | ] eqn:Hr.
      2:{ left. right. left. exists n.
          split; [ exact Hv | split; [ exact Hat | split; [ exact Hns | ] ] ].
          intros s0 p0 [= <-] _. exact Hr. }
      (* A symbol of a static set that changes. *)
      right.
      pose proof (HRC _ _ _ Hv) as Hstep.
      cbn [rebuilt_static_changed_step] in Hstep.
      destruct Hstep as (-> & Hmcf & _).
      cbn [closure_in_set] in Hcis.
      destruct (lookup s (static_values statics)) as [allocated | ] eqn:Hls;
        [ | discriminate Hcis ].
      pose proof (Hst_ch s n (Value_symbol s) allocated r Hv Hls Hr) as Hsc.
      destruct allocated as [code0 vs0 | slot csyms fdecls vs | | | | | ];
        cbn [static_set_changed_rebuilt] in Hsc; try contradiction.
      destruct (lookup slot fdecls) as [id | ] eqn:Hl; cbn in Hcis;
        [ | discriminate Hcis ].
      destruct Hsc as (sites & vs_mid & vs' & Hsite & Hsites & Hslots & Hcr
                       & Hfst & Hcs & Hall).
      destruct (allocation_repr_some _ r Hr) as [Hhs Hlr].
      exists slot, fdecls, vs, vs_mid, sites, r.
      split; [ unfold is_bound; rewrite Hl; reflexivity | ].
      split; [ exact Hsites | split; [ exact Hslots | ] ].
      split; [ rewrite Hsite; exact (Hat _ Hmcf Hhs) | ].
      split; [ rewrite Hsite; exact Hlr | ].
      right. exists csyms, s, vs'.
      split; [ reflexivity | split; [ reflexivity | ] ].
      split; [ exact Hcs | split; [ exact Hfst | ] ].
      split; [ exact Hcr | exact Hall ]. }
  pose proof (HRC _ _ _ Hv) as Hv1.
  cbn [rebuilt_static_changed_step rebuilt_changed_step] in Hv1.
  destruct Hv1 as (sites & vs' & Hmcf & Hsites & Hslots & Hm).
  destruct (proj1 (is_bound_lookup slot fdecls) Hb) as [id Hl].
  assert (Hhs : s_has_source sol (sites slot) = true).
  { apply (has_source_function_slot _ _ _ Hc _ _ (sites slot)
             (proj2 (Hsites slot id Hl slot (sites slot)) (conj Hb eq_refl))
             eq_refl). }
  pose proof (Hat _ Hmcf Hhs) as Hd.
  rewrite (allocation_repr_source sol reprs _ Hhs) in Hm.
  destruct (Keyed.lookup node_eqb (sites slot) reprs) as [r | ] eqn:Hlr.
  - right. exists slot, fdecls, vs, vs', sites, r.
    split; [ exact Hb | split; [ exact Hsites | split; [ exact Hslots | ] ] ].
    split; [ exact Hd | split; [ exact Hlr | ] ].
    left. split; [ reflexivity | exact Hm ].
  - subst v'. left. right. right. exists sites, slot. split; [ | exact Hlr ].
    exists fdecls, vs, vs'.
    split; [ left; split; reflexivity | auto ].
Qed.

(* What a closure that changes is in the first run and in the third: the
   closure of a set in both, or a symbol bound to the closure of a static
   set. *)
Lemma changed_cases (m : rewrite_metadata) (v v' : value) :
  changed_ext m v v' ->
  (∃ (slot : function_slot) (fdecls : list (function_slot * code_id))
     (vs : list (value_slot * value)),
     v = Value_closure_of_set slot fdecls vs
     ∧ ∃ (slot' : function_slot) (fdecls' : list (function_slot * code_id))
         (vs' : list (value_slot * value)),
         v' = Value_closure_of_set slot' fdecls' vs')
  ∨ ∃ (s : symbol)
      (p : function_slot * list (function_slot * code_id)
           * list (value_slot * value)),
      v = Value_symbol s ∧ v' = Value_symbol s
      ∧ closure_in_set statics v = Some p.
Proof.
  intros (slot & fdecls & vs & vs_mid & sites & r & Hb & _ & _ & _ & _ & Hp).
  destruct Hp as [[-> Hcr] | (csyms & s & vs' & -> & -> & Hs & _ & _ & Hall)].
  - left. exists slot, fdecls, vs. split; [ reflexivity | ].
    destruct Hcr as (d & a & b & _ & -> & _). eauto.
  - right. exists s, (slot, fdecls, vs).
    split; [ reflexivity | split; [ reflexivity | ] ].
    destruct (proj1 (is_bound_lookup slot fdecls) Hb) as [id Hl].
    destruct (Hall slot s Hs) as [H1 _].
    cbn [closure_in_set]. rewrite H1, Hl. reflexivity.
Qed.

Lemma closure_with_in_set (sites : function_slot -> node)
    (slot : function_slot) (m : rewrite_metadata) (v v' : value) :
  closure_with sites slot m v v' ->
  ∃ (slot' : function_slot) (fdecls : list (function_slot * code_id))
    (vs : list (value_slot * value)),
    closure_in_set statics v = Some (slot', fdecls, vs).
Proof.
  intros (fdecls & vs & vs' & Hp & Hb & _). exists slot, fdecls, vs.
  exact (proj1 (closure_pair_in_set statics statics' _ _ _ _ _ _ Hp Hb)).
Qed.

Lemma rel_u_kind (m : rewrite_metadata) (v v' : value) :
  rel_u m v v' -> kind_of_value v' = kind_of_value v.
Proof.
  intros [[(c & -> & ->) | [(n & Hv & _)
                           | (sites & slot & (fdecls & vs & vs' & Hp & _)
                              & _)]]
         | H].
  - reflexivity.
  - exact (rw_kind G sol reprs RC HRC v n v' Hv).
  - destruct Hp as [[-> ->] | (csyms & s & -> & -> & _)]; reflexivity.
  - destruct (changed_cases m v v' H)
      as [(s & d & vs & -> & s' & d' & vs' & ->) | (s & p & -> & -> & _)];
      reflexivity.
Qed.

Lemma rel_u_const (m : rewrite_metadata) (c : const) (v' : value) :
  rel_u m (Value_const c) v' -> v' = Value_const c.
Proof.
  intros [[(c' & Hc' & ->) | [(n & Hv & _)
                             | (sites & slot & (fdecls & vs & vs' & Hp & _)
                                & _)]]
         | H].
  - reflexivity.
  - apply HRC in Hv.
    cbn [rebuilt_static_changed_step rebuilt_changed_step] in Hv.
    destruct Hv as [_ ->]. reflexivity.
  - destruct Hp as [[Habs _] | (csyms & s & Habs & _)]; discriminate Habs.
  - destruct (changed_cases _ _ _ H)
      as [(s & d & vs & Habs & _) | (s & p & Habs & _)];
      discriminate Habs.
Qed.

Lemma rel_u_of_const (m : rewrite_metadata) (c : const) :
  rel_u m (Value_const c) (Value_const c).
Proof. left. left. exists c. split; reflexivity. Qed.

Lemma rel_u_unallocated (m : rewrite_metadata) (v v' : value) :
  unallocated v -> rel_u m v v' -> v' = v.
Proof.
  intros Hu [[(c & -> & ->) | [(n & Hv & _)
                              | (sites & slot & (fdecls & vs & vs' & Hp & _)
                                 & _)]]
            | H].
  - reflexivity.
  - apply HRC in Hv.
    destruct Hu as [(c & ->) | (s & ->)];
      cbn [rebuilt_static_changed_step rebuilt_changed_step] in Hv.
    + destruct Hv as [_ ->]. reflexivity.
    + destruct Hv as [-> _]. reflexivity.
  - destruct Hp as [[-> _] | (csyms & s & -> & -> & _)]; [ | reflexivity ].
    destruct Hu as [(c & Hc') | (s & Hs)]; discriminate.
  - destruct (changed_cases _ _ _ H)
      as [(s & d & vs & -> & _) | (s & p & -> & -> & _)]; [ | reflexivity ].
    destruct Hu as [(c & Hc') | (s0 & Hs)]; discriminate.
Qed.

Lemma rc_not_null (v : value) (n : node) (v' : value) :
  RC v n v' -> v <> Value_const Null -> v' <> Value_const Null.
Proof.
  intros Hv Hnull. apply HRC in Hv.
  destruct v; cbn [rebuilt_static_changed_step rebuilt_changed_step] in Hv;
    try contradiction.
  - destruct Hv as [_ ->]. exact Hnull.
  - destruct Hv as (sites & vs' & _ & _ & _ & Hm).
    destruct (allocation_repr sol reprs (sites slot)) as [r | ].
    + destruct Hm as (d & a & b & _ & -> & _). discriminate.
    + subst v'. discriminate.
  - destruct Hv as [-> _]. discriminate.
  - destruct Hv as (a & fields' & _ & _ & -> & _). discriminate.
  - destruct Hv as (elements' & ->). discriminate.
  - destruct Hv as (a & bn & from & _ & _ & _ & _ & ->).
    destruct (s_field_used sol a (Field_boxed_number bn)); discriminate.
  - destruct Hv as (closure' & args' & ->). discriminate.
Qed.

Lemma rel_u_not_null (m : rewrite_metadata) (v v' : value) :
  rel_u m v v' -> v <> Value_const Null -> v' <> Value_const Null.
Proof.
  intros [[(c & -> & ->) | [(n & Hv & _)
                           | (sites & slot & (fdecls & vs & vs' & Hp & _)
                              & _)]]
         | H] Hnull.
  - exact Hnull.
  - exact (rc_not_null v n v' Hv Hnull).
  - destruct Hp as [[_ ->] | (csyms & s & _ & -> & _)]; discriminate.
  - destruct (changed_cases _ _ _ H)
      as [(s & d & vs & _ & s' & d' & vs' & ->) | (s & p & _ & -> & _)];
      discriminate.
Qed.

(* A symbol that [RC] relates, bound to what is not the closure of a
   static set, does not change. *)
Lemma symbol_not_set_unchanged (s : symbol) (n : node) (v' : value)
    (allocated : statically_allocated_value) :
  RC (Value_symbol s) n v' ->
  lookup s (static_values statics) = Some allocated ->
  (∀ (slot : function_slot) (csyms : list (function_slot * symbol))
     (fdecls : list (function_slot * code_id))
     (vs : list (value_slot * value)),
     allocated <> Static_closure_of_set slot csyms fdecls vs) ->
  allocation_repr sol reprs (Node_symbol s) = None.
Proof.
  intros Hv Hl Hns.
  destruct (allocation_repr sol reprs (Node_symbol s)) as [r | ] eqn:Hr;
    [ exfalso | reflexivity ].
  pose proof (Hst_ch s n v' allocated r Hv Hl Hr) as Hsc.
  destruct allocated; cbn [static_set_changed_rebuilt] in Hsc;
    try contradiction.
  exact (Hns _ _ _ _ eq_refl).
Qed.

Lemma block_rebuilt_u (m : rewrite_metadata) (v v' : value) (tag : Z)
    (fields : list value) :
  forgets m = false -> rel_u m v v' ->
  block_of statics v = Some (tag, fields) ->
  ∃ (a : node) (fields' : list value),
    describes sol m a ∧ block_of statics' v' = Some (tag, fields')
    ∧ fields_rebuilt (field_rebuilt G sol RC a) 0 fields fields'.
Proof.
  intros Hm [[(c & -> & ->) | [(n & Hv & Hat & _) | (sites & slot & Hcw & _)]]
            | H] Hblock.
  - discriminate Hblock.
  - pose proof (HRC _ _ _ Hv) as Hv1.
    destruct v as [c | code vs | slot decls vs | s | tag0 fields0 | elements
                  | c | l | callee args arity];
      cbn [block_of] in Hblock; try discriminate.
    + destruct (lookup s (static_values statics)) as [allocated | ] eqn:Hl;
        [ | discriminate ].
      destruct allocated; try discriminate. injection Hblock as <- <-.
      cbn [rebuilt_static_changed_step] in Hv1.
      destruct Hv1 as (-> & Hmcf & Hhus).
      pose proof (proj1 (Halloc s _ Hl)) as Hhs.
      pose proof (symbol_not_set_unchanged s n _ _ Hv Hl
                    (fun _ _ _ _ H => ltac:(discriminate H))) as Hnc.
      pose proof (Hst s _ Hl Hhus Hnc) as Hsr.
      cbn [static_rebuilt_with] in Hsr.
      destruct Hsr as (fields' & Hl' & Hfields).
      exists (Node_symbol s), fields'. split; [ exact (Hat _ Hmcf Hhs) | ].
      split; [ cbn [block_of]; rewrite Hl'; reflexivity | exact Hfields ].
    + injection Hblock as <- <-.
      cbn [rebuilt_static_changed_step rebuilt_changed_step] in Hv1.
      destruct Hv1 as (a & fields' & Hmcf & Hhs & -> & Hfields).
      exists a, fields'.
      split; [ exact (Hat a Hmcf Hhs) | ].
      split; [ reflexivity | exact Hfields ].
  - exfalso. destruct (closure_with_in_set _ _ _ _ _ Hcw)
      as (s0 & d0 & vs0 & Hcis).
    rewrite (proj1 (closure_not_other _ _ _ Hcis)) in Hblock.
    discriminate Hblock.
  - destruct (changed_cases _ _ _ H)
      as [(s & d & vs & -> & _) | (s & p & -> & _ & Hcis)];
      [ discriminate Hblock | ].
    rewrite (proj1 (closure_not_other _ _ _ Hcis)) in Hblock.
    discriminate Hblock.
Qed.

Lemma boxed_rebuilt_u (m : rewrite_metadata) (v v' : value)
    (k : boxable_number) (c : const) :
  forgets m = false -> rel_u m v v' ->
  boxed_number_of statics v = Some c -> kind_of_const c = unboxed_kind k ->
  forgets (follow_field ctx m (Field_boxed_number k)) = false ->
  boxed_number_of statics' v' = Some c.
Proof.
  intros Hm [[(c0 & -> & ->) | [(n & Hv & Hat & _) | (sites & slot & Hcw & _)]]
            | H] Hbox Hkc Hff.
  - discriminate Hbox.
  - pose proof (HRC _ _ _ Hv) as Hv1.
    destruct v as [c0 | code vs | slot decls vs | s | tag0 fields0 | elements
                  | c0 | l | callee args arity];
      cbn [boxed_number_of] in Hbox; try discriminate.
    + destruct (lookup s (static_values statics)) as [allocated | ] eqn:Hl;
        [ | discriminate ].
      cbn [rebuilt_static_changed_step] in Hv1.
      destruct Hv1 as (-> & Hmcf & Hhus).
      assert (Hnc : allocation_repr sol reprs (Node_symbol s) = None).
      { apply (symbol_not_set_unchanged s n _ _ Hv Hl).
        intros slot csyms fdecls vs ->. discriminate Hbox. }
      pose proof (Hst s allocated Hl Hhus Hnc) as Hsr.
      destruct allocated as [ | | | contents | | | ]; try discriminate.
      cbn [static_rebuilt_with] in Hsr. cbn [boxed_number_of]. rewrite Hsr.
      exact Hbox.
    + cbn [rebuilt_static_changed_step rebuilt_changed_step] in Hv1.
      destruct Hv1 as (a & bn & from & Hmcf & Hhs & Hbn & Hcons & ->).
      pose proof (boxable_kind_eq bn k c0 c Hbn Hbox Hkc) as <-.
      destruct (s_field_used sol a (Field_boxed_number bn)) eqn:Hfu;
        [ exact Hbox | exfalso ].
      rewrite (follow_field_forgets ctx is_local Hc m a from _
                 (Hat a Hmcf Hhs) Hm Hcons (not_local_boxed is_local Hlocal bn)
                 Hfu) in Hff.
      discriminate Hff.
  - exfalso. destruct (closure_with_in_set _ _ _ _ _ Hcw)
      as (s0 & d0 & vs0 & Hcis).
    rewrite (proj1 (proj2 (closure_not_other _ _ _ Hcis))) in Hbox.
    discriminate Hbox.
  - destruct (changed_cases _ _ _ H)
      as [(s & d & vs & -> & _) | (s & p & -> & _ & Hcis)];
      [ discriminate Hbox | ].
    rewrite (proj1 (proj2 (closure_not_other _ _ _ Hcis))) in Hbox.
    discriminate Hbox.
Qed.

Lemma string_rebuilt_u (m : rewrite_metadata) (v v' : value)
    (bytes : list Z) :
  forgets m = false -> rel_u m v v' ->
  string_of statics v = Some bytes -> string_of statics' v' = Some bytes.
Proof.
  intros Hm [[(c & -> & ->) | [(n & Hv & Hat & _) | (sites & slot & Hcw & _)]]
            | H] Hstr.
  - discriminate Hstr.
  - pose proof (HRC _ _ _ Hv) as Hv1.
    destruct v as [c | code vs | slot decls vs | s | tag0 fields0 | elements
                  | c | l | callee args arity];
      cbn [string_of] in Hstr; try discriminate.
    destruct (lookup s (static_values statics)) as [allocated | ] eqn:Hl;
      [ | discriminate ].
    destruct allocated; try discriminate. injection Hstr as <-.
    cbn [rebuilt_static_changed_step] in Hv1.
    destruct Hv1 as (-> & _ & Hhus).
    pose proof (symbol_not_set_unchanged s n _ _ Hv Hl
                  (fun _ _ _ _ H => ltac:(discriminate H))) as Hnc.
    pose proof (Hst s _ Hl Hhus Hnc) as Hsr.
    cbn [static_rebuilt_with] in Hsr.
    cbn [string_of]. rewrite Hsr. reflexivity.
  - exfalso. destruct (closure_with_in_set _ _ _ _ _ Hcw)
      as (s0 & d0 & vs0 & Hcis).
    rewrite (proj2 (proj2 (closure_not_other _ _ _ Hcis))) in Hstr.
    discriminate Hstr.
  - destruct (changed_cases _ _ _ H)
      as [(s & d & vs & -> & _) | (s & p & -> & _ & Hcis)];
      [ discriminate Hstr | ].
    rewrite (proj2 (proj2 (closure_not_other _ _ _ Hcis))) in Hstr.
    discriminate Hstr.
Qed.

Definition rw_sound_u
    (rw : rewrite_metadata -> flambda_type -> flambda_type) : Prop :=
  ∀ (m : rewrite_metadata) (t : flambda_type) (v v' : value),
    type_in_fragment_with loose valuation t -> rel_u m v v' ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v' (rw m t).

Section With_rw_u.

Variable rw : rewrite_metadata -> flambda_type -> flambda_type.
Hypothesis Hrw : rw_sound_u rw.
Hypothesis Hrwf :
  fix_deleted_field fx = true
  ∨ rw_forgets statics statics' valuation valuation' loose rw.

Lemma field_sound_u (m : rewrite_metadata) (a : node) (k : nat)
    (field field' : value) (ty : flambda_type) :
  forgets m = false -> describes sol m a ->
  field_rebuilt G sol RC a k field field' ->
  type_in_fragment_with loose valuation ty ->
  type_satisfied statics valuation field ty ->
  type_satisfied statics' valuation' field' (rewrite_field fx ctx rw m k ty).
Proof.
  intros Hm Hd (from & Hcons & Hused & Hunused) Hfr Hsat.
  assert (Hk : kind_of_value field' = kind_of_value field).
  { destruct (s_field_used sol a (Field_block k (kind_of_value field)));
      [ exact (rw_kind G sol reprs RC HRC _ _ _ (proj2 (Hused eq_refl)))
      | rewrite (Hunused eq_refl); reflexivity ]. }
  unfold rewrite_field, block_slot. cbv zeta.
  destruct (deleted_field fx (follow_field ctx m (Field_block k (kind ty))))
    eqn:Hdel; [ exact (sat_unknown_of_kind _ _ _ _ field field' ty Hsat Hk) | ].
  rewrite <- (type_satisfied_kind _ _ _ _ Hsat) in Hdel |- *.
  destruct (s_field_used sol a (Field_block k (kind_of_value field)))
    eqn:Hfu.
  - destruct (Hused eq_refl) as [Hhu Hrv].
    apply (Hrw _ ty field field' Hfr); [ | exact Hsat ].
    apply (rel_of_rc _ from _ _ Hrv).
    exact (follow_field_at ctx is_local Hc m a from _ Hd Hm Hcons
             (not_local_block is_local Hlocal k _) Hfu).
  - rewrite (Hunused eq_refl).
    pose proof (follow_field_unused ctx is_local Hc m a from _ Hd Hm Hcons
                  (not_local_block is_local Hlocal k _) Hfu) as Hff.
    rewrite Hff in Hdel |- *.
    destruct Hrwf as [Hdf | Hrwf'];
      [ unfold deleted_field in Hdel; rewrite Hdf in Hdel;
        discriminate Hdel | ].
    apply (Hrwf' At_least_one_source_no_usages ty field _ eq_refl Hfr Hsat).
    reflexivity.
Qed.

Lemma fields_sound_u (m : rewrite_metadata) (a : node) :
  forgets m = false -> describes sol m a ->
  ∀ (tys : list flambda_type) (k : nat) (fields fields' : list value),
    fields_rebuilt (field_rebuilt G sol RC a) k fields fields' ->
    (∀ ty : flambda_type,
       ty ∈ tys -> type_in_fragment_with loose valuation ty) ->
    fields_satisfied (type_satisfied statics valuation) tys fields ->
    fields_satisfied (type_satisfied statics' valuation')
      (map (fun p => rewrite_field fx ctx rw m (fst p) (snd p))
         (combine (seq k (length tys)) tys))
      fields'.
Proof.
  intros Hm Hd tys. induction tys as [ | ty tys IH];
    intros k fields fields' Hfields Hfr Hfs; [ exact I | ].
  destruct fields as [ | field fields]; destruct fields' as [ | field' fields'];
    cbn [fields_rebuilt] in Hfields; try contradiction.
  - cbn. exact I.
  - destruct Hfields as [Hfield Hfields]. destruct Hfs as [Hf Hfs].
    cbn [length seq combine map fst snd]. split.
    + exact (field_sound_u m a k field field' ty Hm Hd Hfield
               (Hfr ty (or_introl eq_refl)) Hf).
    + exact (IH (S k) fields fields' Hfields
               (fun ty' H => Hfr ty' (or_intror H)) Hfs).
Qed.

Lemma block_case_sound_u (m : rewrite_metadata) (a : node) (tag : Z)
    (fields fields' : list value) (case : row_like_block_case) :
  forgets m = false -> describes sol m a ->
  fields_rebuilt (field_rebuilt G sol RC a) 0 fields fields' ->
  (∀ ty : flambda_type,
     ty ∈ case_maps_to case -> type_in_fragment_with loose valuation ty) ->
  row_like_block_case_satisfied statics valuation tag fields case ->
  row_like_block_case_satisfied statics' valuation' tag fields'
    (rewrite_block_case fx ctx rw m case).
Proof.
  intros Hm Hd Hfields Hfr [Hidx [Hfs _]].
  destruct case as [tys idx ext].
  cbn [rewrite_block_case case_maps_to case_index case_env_extension] in *.
  split; [ | split; [ | apply empty_env_extension_satisfied ] ].
  - unfold block_index_satisfied, block_has_shape in *.
    rewrite (fields_rebuilt_length _ 0 fields fields' Hfields).
    rewrite (fields_rebuilt_kinds_rw G sol reprs RC HRC a 0 fields fields'
               Hfields).
    exact Hidx.
  - unfold rewrite_fields.
    exact (fields_sound_u m a Hm Hd tys 0 fields fields' Hfields Hfr Hfs).
Qed.

Lemma blocks_sound_u (m : rewrite_metadata) (a : node) (tag : Z)
    (fields fields' : list value) (blocks : row_like_for_blocks) :
  forgets m = false -> describes sol m a ->
  fields_rebuilt (field_rebuilt G sol RC a) 0 fields fields' ->
  shaped_blocks_with loose blocks = true
  ∧ (∀ (s : simple) (k : flambda_kind) (w : value),
       (s, k) ∈ aliases_of_row_like_for_blocks blocks ->
       eval_simple valuation s = Some w -> unallocated w) ->
  row_like_for_blocks_satisfied statics valuation tag fields blocks ->
  row_like_for_blocks_satisfied statics' valuation' tag fields'
    (rewrite_row_like_for_blocks fx ctx rw m blocks).
Proof.
  intros Hm Hd Hfields [Hcf Hal] Hsat.
  destruct blocks as [known other am].
  cbn [rewrite_row_like_for_blocks].
  rewrite row_like_for_blocks_find_iff in Hsat |- *.
  rewrite keyed_lookup_map_values.
  match goal with
  | |- context [option_map _ ?l] =>
    destruct l as [[case | ] | ] eqn:Hl
  end;
    cbn [option_map].
  - apply (block_case_sound_u m a tag fields fields' case Hm Hd Hfields);
      [ | exact Hsat ].
    apply (known_case_fragment valuation known other am tag case Hcf Hal).
    exact (keyed_lookup_in _ Z.eqb_eq tag _ known Hl).
  - exact I.
  - destruct other as [case | ]; [ | contradiction ].
    exact (block_case_sound_u m a tag fields fields' case Hm Hd Hfields
             (other_case_fragment valuation known case am Hcf Hal) Hsat).
Qed.

Lemma non_null_sound_u (m : rewrite_metadata)
    (head : head_of_kind_value_non_null) (v v' : value) :
  forgets m = false -> non_null_in_fragment loose valuation head ->
  rel_u m v v' -> v <> Value_const Null ->
  head_of_kind_value_non_null_satisfied statics valuation v head ->
  match rewrite_head_of_kind_value_non_null fx ctx rw m head with
  | Unknown => kind_of_value v' = Value
  | Bottom => False
  | Ok head' => head_of_kind_value_non_null_satisfied statics' valuation' v'
                  head'
  end.
Proof.
  intros Hm Hfr Hv Hnn Hsat.
  destruct head as [is_int immediates get_tag blocks extensions is_unique
                   | am | k contents am | closures am | strs].
  - cbn [rewrite_head_of_kind_value_non_null].
    rewrite variant_satisfied in Hsat |- *.
    destruct Hsat as [(i & -> & _ & Himm & _)
                     | (tag & fields & Hblock & _ & _ & Hblocks & _)].
    + left. rewrite (rel_u_const m _ v' Hv). exists i.
      split; [ reflexivity | split; [ exact I | split; [ | exact I ] ] ].
      destruct immediates as [ty | ]; [ | exact I ].
      apply (Hrw m ty (Value_const (Naked_immediate i))
               (Value_const (Naked_immediate i))).
      * exact (immediates_fragment valuation is_int ty get_tag blocks
                 extensions is_unique Hfr).
      * apply rel_u_of_const.
      * exact Himm.
    + destruct (block_rebuilt_u m v v' tag fields Hm Hv Hblock)
        as (a & fields' & Hd & Hblock' & Hfields).
      right. exists tag, fields'.
      split; [ exact Hblock' | split; [ exact I | split; [ exact I | ] ] ].
      split; [ | exact I ].
      destruct blocks as [blocks | ]; [ | exact I ].
      exact (blocks_sound_u m a tag fields fields' blocks Hm Hd Hfields
               (blocks_fragment valuation is_int immediates get_tag blocks
                  extensions is_unique Hfr)
               Hblocks).
  - rewrite mutable_block_head_satisfied in Hsat. contradiction.
  - cbn [rewrite_head_of_kind_value_non_null]. rewrite Hfix_boxed.
    rewrite boxed_number_satisfied in Hsat.
    destruct Hsat as (c & Hbox & Hkc & Hcontents).
    destruct (forgets (follow_field ctx m (Field_boxed_number k))) eqn:Hff;
      cbn [andb].
    + rewrite (rel_u_kind m v v' Hv).
      exact (boxed_number_of_kind statics v c Hbox).
    + rewrite boxed_number_satisfied. exists c.
      split; [ exact (boxed_rebuilt_u m v v' k c Hm Hv Hbox Hkc Hff) | ].
      split; [ exact Hkc | ].
      apply (Hrw m contents (Value_const c) (Value_const c)
               (contents_fragment valuation k contents am Hfr));
        [ apply rel_u_of_const | exact Hcontents ].
  - cbn [rewrite_head_of_kind_value_non_null].
    destruct closures as [[ | b known]].
    + rewrite closures_satisfied in Hsat.
      destruct Hsat as (slot & fdecls & vs & _ & Hrow).
      rewrite row_like_for_closures_lookup_iff in Hrow.
      destruct Hrow as (case & Hl & _). discriminate Hl.
    + rewrite (rel_u_kind m v v' Hv).
      exact (proj1 (head_non_null_kind _ _ _ _ Hsat)).
  - cbn [rewrite_head_of_kind_value_non_null].
    rewrite string_satisfied in Hsat |- *.
    destruct Hsat as (bytes & Hstr & Hin). exists bytes.
    split; [ exact (string_rebuilt_u m v v' bytes Hm Hv Hstr) | exact Hin ].
Qed.

Lemma head_value_sound_u (m : rewrite_metadata) (head : head_of_kind_value)
    (v v' : value) :
  forgets m = false ->
  type_in_fragment_with loose valuation (Type_value (Ok (No_alias head))) ->
  rel_u m v v' ->
  head_of_kind_value_satisfied statics valuation v head ->
  head_of_kind_value_satisfied statics' valuation' v'
    (rewrite_head_of_kind_value fx ctx rw m head).
Proof.
  intros Hm Hfr Hv Hsat. destruct head as [non_null is_null].
  cbn [rewrite_head_of_kind_value].
  rewrite head_of_kind_value_satisfied_eq in Hsat |- *.
  destruct Hsat as [[Hnull His] | [Hnn [Hpart His]]].
  - left. subst v. rewrite (rel_u_const m Null v' Hv).
    split; [ reflexivity | ].
    destruct is_null; [ contradiction | exact I ].
  - right. split; [ exact (rel_u_not_null m v v' Hv Hnn) | ].
    split; [ | destruct is_null; exact I ].
    destruct non_null as [ | h | ]; [ | | contradiction ].
    + rewrite (rel_u_kind m v v' Hv). exact Hpart.
    + exact (non_null_sound_u m h v v' Hm
               (head_fragment valuation h is_null Hfr) Hv Hnn Hpart).
Qed.

Lemma expanded_sound_u (m : rewrite_metadata) (e : Expanded_type.t)
    (v v' : value) :
  forgets m = false ->
  type_in_fragment_with loose valuation (Expanded_type.to_type e) ->
  rel_u m v v' ->
  type_satisfied statics valuation v (Expanded_type.to_type e) ->
  type_satisfied statics' valuation' v' (rewrite_expanded_head fx ctx rw m e).
Proof.
  intros Hm Hfr Hv Hsat.
  destruct e as [k [ | h | ]]; unfold rewrite_expanded_head;
    cbn [Expanded_type.descr Expanded_type.kind Expanded_type.to_type] in *.
  - apply unknown_satisfied. rewrite (rel_u_kind m v v' Hv).
    exact (proj1 (unknown_satisfied _ _ _ _) Hsat).
  - destruct h as [hv | hi | kn ns | hr | hreg].
    + rewrite type_satisfied_value in Hsat |- *.
      exact (head_value_sound_u m hv v v' Hm Hfr Hv Hsat).
    + rewrite type_satisfied_naked_immediate in Hsat |- *.
      cbn [descr_satisfied] in Hsat |- *.
      destruct Hsat as (i & -> & Hnum & _).
      rewrite (rel_u_const m _ v' Hv). exists i.
      split; [ reflexivity | split; [ exact Hnum | ] ].
      intros relation n [].
    + rewrite type_satisfied_naked_number in Hsat |- *.
      cbn [descr_satisfied] in Hsat |- *.
      destruct Hsat as (c & n & -> & Hk & Hn & Hin).
      rewrite (rel_u_const m _ v' Hv). exists c, n. auto.
    + rewrite type_satisfied_rec_info in Hsat |- *.
      cbn [descr_satisfied] in Hsat |- *.
      rewrite (rel_u_kind m v v' Hv). exact Hsat.
    + rewrite type_satisfied_region in Hsat |- *.
      cbn [descr_satisfied] in Hsat |- *.
      rewrite (rel_u_kind m v v' Hv). exact Hsat.
  - exfalso. exact (bottom_satisfied _ _ _ _ Hsat).
Qed.

Lemma identity_sound_u (m : rewrite_metadata) (t : flambda_type)
    (v v' : value) :
  forgets m = false -> type_in_fragment_with loose valuation t ->
  rel_u m v v' -> type_satisfied statics valuation v t ->
  type_satisfied statics' valuation' v' (rewrite_identity fx ctx tenv rw m t).
Proof.
  intros Hm Ht Hv Hsat. unfold rewrite_identity.
  destruct (expand_head tenv t) as [e | ] eqn:He;
    [ | exact (sat_unknown_of_kind statics statics' valuation valuation' v v'
                 t Hsat (rel_u_kind m v v' Hv)) ].
  pose proof (expand_head_sound statics valuation tenv t e v Henv Hsat He)
    as Hsat_e.
  pose proof (expand_head_fragment valuation tenv Hfrag t e He Ht) as Hfr_e.
  pose proof (expanded_sound_u m e v v' Hm Hfr_e Hv Hsat_e) as Hmain.
  destruct (must_be_singleton (rewrite_expanded_head fx ctx rw m e))
    as [[c | ] | ] eqn:Hmb; try exact Hmain.
  pose proof (must_be_singleton_satisfied _ _ v' _ c Hmb Hmain) as ->.
  apply alias_satisfied.
  split; [ reflexivity | exact (type_satisfied_kind _ _ _ _ Hmain) ].
Qed.

End With_rw_u.

(* The rewriting with changes, under a metadata that forgets. *)
Lemma changed_rule_forgets (m : rewrite_metadata) (t : flambda_type) :
  forgets m = true -> changed_rule fx ctxu tenv reprs m t = None.
Proof. intros H. unfold changed_rule. rewrite H. reflexivity. Qed.

Lemma rewrite_forgets_u (Hfix_alias : fix_alias fx = true) (fuel : nat) :
  rw_forgets statics statics' valuation valuation' loose
    (rewrite_arbitrary_u fx ctxu tenv canon cm reprs fuel)
  ∧ rw_forgets statics statics' valuation valuation' loose
      (rewrite_u fx ctxu tenv canon cm reprs fuel).
Proof.
  induction fuel as [ | fuel [IHa IHr]]; split; intros m t v v' Hm Ht Hv Hk.
  - exact (sat_unknown_of_kind _ _ _ _ v v' t Hv Hk).
  - exact (sat_unknown_of_kind _ _ _ _ v v' t Hv Hk).
  - cbn [rewrite_arbitrary_u].
    destruct (get_alias_opt t) as [s | ] eqn:Ha;
      [ | exact (IHr m t v v' Hm Ht Hv Hk) ].
    pose proof (proj1 (get_alias_satisfied _ _ v t s Ha) Hv) as [Hs Hkt].
    destruct (Typing_env.get_canonical_simple_exn tenv
                (Some Name_mode.in_types) None s)
      as [[[x | sym | c] | ] | ] eqn:Hcan;
      try (rewrite Hfix_alias, Hm;
           exact (sat_unknown_of_kind _ _ _ _ v v' t Hv Hk));
      try exact (sat_unknown_of_kind _ _ _ _ v v' t Hv Hk).
    pose proof (canonical_eval tenv statics valuation Henv s (Const c) Hcan)
      as Hceq.
    rewrite Hs in Hceq. cbn in Hceq. injection Hceq as <-.
    apply (IHr m (type_for_const c) (Value_const c) v' Hm).
    + apply type_for_const_fragment.
    + apply type_for_const_satisfied.
    + exact Hk.
  - cbn [rewrite_u]. rewrite (changed_rule_forgets m t Hm).
    unfold rewrite_rule. rewrite Hm.
    exact (sat_unknown_of_kind _ _ _ _ v v' t Hv Hk).
Qed.

(* At a field of a block that no use reads, as [fields_forget]. *)
Lemma fields_forget_u (fuel : nat) :
  fix_deleted_field fx = true
  ∨ rw_forgets statics statics' valuation valuation' loose
      (rewrite_arbitrary_u fx ctxu tenv canon cm reprs fuel).
Proof.
  destruct Hfix_fields as [Ha | Hd]; [ right | left; exact Hd ].
  exact (proj1 (rewrite_forgets_u Ha fuel)).
Qed.

(* [closure_under_view], with the allocations named. *)
Lemma closure_with_view (sites : function_slot -> node)
    (slot0 : function_slot) (m : rewrite_metadata) (v v' : value)
    (slot : function_slot) (fdecls : list (function_slot * code_id))
    (vs : list (value_slot * value)) :
  closure_with sites slot0 m v v' ->
  closure_in_set statics v = Some (slot, fdecls, vs) ->
  ∃ vs' : list (value_slot * value),
    slot0 = slot
    ∧ closure_in_set statics' v' = Some (slot, fdecls, vs')
    ∧ describes sol m (sites slot)
    ∧ set_sites G fdecls sites
    ∧ for_all_bindings
        (value_slot_rebuilt G sol RC fdecls sites vs') vs
    ∧ ∀ (g : function_slot) (c' : value),
        is_bound g fdecls = true ->
        project_function_slot statics' slot g v' = Some c' ->
        ∃ c : value,
          project_function_slot statics slot g v = Some c
          ∧ (unallocated c -> c' = c)
          ∧ ∀ mg : rewrite_metadata,
              describes sol mg (sites g) -> closure_with sites g mg c c'.
Proof.
  intros (fdecls0 & vs0 & vs' & Hp & Hb & Hsites & Hslots & Hd) Hcis.
  destruct (closure_pair_in_set statics statics' _ _ _ _ _ _ Hp Hb)
    as [Hcis0 Hcis'].
  rewrite Hcis0 in Hcis. injection Hcis as -> -> ->.
  exists vs'.
  split; [ reflexivity | split; [ exact Hcis' | ] ].
  split; [ exact Hd | split; [ exact Hsites | split; [ exact Hslots | ] ] ].
  destruct (proj1 (is_bound_lookup slot fdecls) Hb) as [id Hl].
  intros g c' Hg Hpc'.
  destruct (proj1 (is_bound_lookup g fdecls) Hg) as [idg Hlg].
  destruct Hp as [[-> ->] | (csyms & s & -> & -> & Hs & Hall)].
  - cbn [project_function_slot] in Hpc' |- *.
    rewrite Pos.eqb_refl, Hl, Hlg in Hpc' |- *. cbn in Hpc' |- *.
    injection Hpc' as <-.
    exists (Value_closure_of_set g fdecls vs).
    split; [ reflexivity | split ].
    + intros [(c0 & Hc0) | (s0 & Hs0)]; discriminate.
    + intros mg Hdg. exists fdecls, vs, vs'.
      split; [ left; split; reflexivity | ].
      split; [ exact Hg | split; [ exact Hsites | split; [ exact Hslots | ] ] ].
      exact Hdg.
  - destruct (Hall slot s Hs) as [H1 H2].
    cbn [project_function_slot] in Hpc' |- *.
    rewrite H1. rewrite H2 in Hpc'.
    rewrite Pos.eqb_refl, Hl, Hlg in Hpc' |- *. cbn in Hpc' |- *.
    destruct (lookup g csyms) as [s_g | ] eqn:Hsg; [ | discriminate Hpc' ].
    cbn in Hpc' |- *. injection Hpc' as <-.
    exists (Value_symbol s_g). split; [ reflexivity | split; [ auto | ] ].
    intros mg Hdg. exists fdecls, vs, vs'.
    split; [ right; exists csyms, s_g; auto | ].
    split; [ exact Hg | split; [ exact Hsites | split; [ exact Hslots | ] ] ].
    exact Hdg.
Qed.

(* [closure_rebuilt_view] of a closure that does not change. *)
Lemma closure_rebuilt_view_u (m : rewrite_metadata) (v v' : value)
    (slot : function_slot) (fdecls : list (function_slot * code_id))
    (vs : list (value_slot * value)) :
  forgets m = false -> unchanged_ext m v v' ->
  closure_in_set statics v = Some (slot, fdecls, vs) ->
  ∃ (sites : function_slot -> node) (vs' : list (value_slot * value)),
    closure_in_set statics' v' = Some (slot, fdecls, vs')
    ∧ describes sol m (sites slot)
    ∧ set_sites G fdecls sites
    ∧ for_all_bindings
        (value_slot_rebuilt G sol RC fdecls sites vs') vs
    ∧ Keyed.lookup node_eqb (sites slot) reprs = None
    ∧ ∀ (g : function_slot) (c' : value),
        is_bound g fdecls = true ->
        project_function_slot statics' slot g v' = Some c' ->
        ∃ c : value,
          project_function_slot statics slot g v = Some c
          ∧ (unallocated c -> c' = c)
          ∧ (loose = true ->
             ∀ mg : rewrite_metadata,
               describes sol mg (sites g) -> closure_with sites g mg c c').
Proof.
  intros Hm [(c & -> & ->) | [(n & Hv & Hat & Hns & Hncs)
                             | (sites & slot0 & Hcw & Hnone)]] Hcis.
  { discriminate Hcis. }
  2:{ destruct (closure_with_view sites slot0 m v v' slot fdecls vs Hcw Hcis)
        as (vs' & -> & Hcis' & Hd & Hsites & Hslots & Hproj).
      exists sites, vs'.
      split; [ exact Hcis' | split; [ exact Hd | split; [ exact Hsites | ] ] ].
      split; [ exact Hslots | split; [ exact Hnone | ] ].
      intros g c' Hg Hpc'.
      destruct (Hproj g c' Hg Hpc') as (c & Hpc & Hu & Hcu').
      exists c.
      split; [ exact Hpc | split; [ exact Hu | intros _; exact Hcu' ] ]. }
  apply HRC in Hv.
  destruct v as [c | code vs0 | slot0 fdecls0 vs0 | s | tag fields | elements
                | c | l | callee args arity];
    cbn [closure_in_set] in Hcis; try discriminate;
    cbn [rebuilt_static_changed_step rebuilt_changed_step] in Hv;
    try contradiction.
  - destruct (lookup slot0 fdecls0) as [id0 | ] eqn:Hl0; cbn in Hcis;
      [ | discriminate ].
    exfalso. assert (Hb : is_bound slot0 fdecls0 = true)
      by (unfold is_bound; rewrite Hl0; reflexivity).
    rewrite (Hns _ _ _ eq_refl) in Hb. discriminate Hb.
  - destruct Hv as (-> & Hmcf & Hhu).
    pose proof (Hncs s _ eq_refl Hcis) as Hnc.
    destruct (lookup s (static_values statics)) as [allocated | ] eqn:Hls;
      [ | discriminate ].
    pose proof (proj1 (Halloc s _ Hls)) as Hhs.
    pose proof (Hst s allocated Hls Hhu Hnc) as Hsr.
    destruct allocated as [code0 vs0 | slot0 csyms fdecls0 vs0 | | | | | ];
      try discriminate.
    + cbn [static_rebuilt_with] in Hsr. contradiction.
    + destruct (lookup slot0 fdecls0) as [id0 | ] eqn:Hl0; cbn in Hcis;
        [ | discriminate ].
      injection Hcis as -> -> ->.
      cbn [static_rebuilt_with] in Hsr.
      destruct Hsr as (sites & vs' & Hls' & Hsite & Hsites & Hslots).
      exists sites, vs'. split.
      { cbn [closure_in_set]. rewrite Hls', Hl0. reflexivity. }
      split.
      { rewrite Hsite. apply (Hat (Node_symbol s) Hmcf).
        exact (proj1 (Halloc s _ Hls)). }
      split; [ exact Hsites | split; [ exact Hslots | ] ].
      split.
      { rewrite Hsite.
        rewrite <- (allocation_repr_source sol reprs _ Hhs). exact Hnc. }
      intros g c' Hg Hpc'.
      assert (Hpeq : project_function_slot statics' slot g (Value_symbol s)
                     = project_function_slot statics slot g (Value_symbol s)).
      { cbn [project_function_slot]. rewrite Hls, Hls'. reflexivity. }
      rewrite Hpeq in Hpc'. exists c'.
      split; [ exact Hpc' | split; [ auto | ] ].
      intros Hlo mg Hdg.
      destruct (Hwhole Hlo s slot csyms fdecls vs Hls Hhu Hnc)
        as [Hs (vs'' & Hall)].
      assert (Hvs : vs'' = vs').
      { destruct (Hall slot s Hs) as [_ H2]. rewrite Hls' in H2.
        injection H2 as ->. reflexivity. }
      subst vs''.
      cbn [project_function_slot] in Hpc'. rewrite Hls in Hpc'.
      rewrite Pos.eqb_refl, Hl0 in Hpc'.
      destruct (proj1 (is_bound_lookup g fdecls) Hg) as [idg Hlg].
      rewrite Hlg in Hpc'. cbn in Hpc'.
      destruct (lookup g csyms) as [s_g | ] eqn:Hsg; [ | discriminate Hpc' ].
      cbn in Hpc'. injection Hpc' as <-.
      exists fdecls, vs, vs'.
      split; [ right; exists csyms, s_g; auto | ].
      split; [ exact Hg | split; [ exact Hsites | split; [ exact Hslots | ] ] ].
      exact Hdg.
Qed.

(* A node that is not a key of [reprs]. *)
Lemma lookup_not_mem (c : node) :
  mem_node c (map fst reprs) = false -> Keyed.lookup node_eqb c reprs = None.
Proof.
  intros H. destruct (Keyed.lookup node_eqb c reprs) as [r | ] eqn:Hl;
    [ exfalso | reflexivity ].
  apply (keyed_lookup_in node_eqb node_eqb_decides) in Hl.
  apply not_true_iff_false in H. apply H. apply mem_node_In.
  apply in_map_iff. exists (c, r). auto.
Qed.

Lemma existsb_none_changed (l : list set_of_closures) :
  existsb
    (fun set : set_of_closures =>
       existsb (fun p => mem_node (fst (snd p)) (rc_changed ctx)) set) l
  = false.
Proof.
  induction l as [ | set l IH]; [ reflexivity | ].
  cbn [existsb]. rewrite IH, orb_false_r.
  induction set as [ | p set IHs]; [ reflexivity | exact IHs ].
Qed.

(* The rule of a closure with changes is that without, where no set
   kept changes. *)
Lemma closure_rule_u (m : rewrite_metadata) (slot : function_slot)
    (am : Alloc_mode.t) (fts : finite_map (Or_unknown.t function_type))
    (cts vsts : finite_map flambda_type) (mn : bool) (spec : closure_rewrite)
    :
  closure_rule fx ctxu m slot am (Closures_entry fts cts vsts) mn
  = Rule_closure spec ->
  closure_rule fx ctx m slot am (Closures_entry fts cts vsts) mn
  = Rule_closure spec
  ∧ ∀ (mbl : must_be_local) (set : set_of_closures) (g : function_slot)
      (c : node) (code : Or_unknown.t code_id),
      set ∈ fst (refine_sets_of_closures fx ctx m slot
                   (map (fun g => (g, entry_code_id
                                        (Closures_entry fts cts vsts) g))
                      (domain cts))
                   mbl) ->
      (g, (c, code)) ∈ set -> Keyed.lookup node_eqb c reprs = None.
Proof.
  intros H.
  assert (Hr : ∀ (cids : list (function_slot * Or_unknown.t code_id))
                 (mbl : must_be_local),
             refine_sets_of_closures fx ctxu m slot cids mbl
             = refine_sets_of_closures fx ctx m slot cids mbl)
    by reflexivity.
  assert (Hfst : ∀ (cids : list (function_slot * Or_unknown.t code_id))
                   (mbl mbl' : must_be_local),
             fst (refine_sets_of_closures fx ctx m slot cids mbl)
             = fst (refine_sets_of_closures fx ctx m slot cids mbl')).
  { intros cids mbl mbl'. unfold refine_sets_of_closures. cbv zeta.
    destruct m; try reflexivity.
    match goal with
    | |- context [if is_nil ?l then _ else _] => destruct (is_nil l)
    end; reflexivity. }
  unfold closure_rule in H |- *. cbv zeta in H |- *.
  rewrite Hr in H.
  match goal with
  | H : (let '(_, _) := refine_sets_of_closures _ _ _ _ ?cids ?mb in _) = _
    |- _ =>
    set (mbi := mb) in H |- *;
    destruct (refine_sets_of_closures fx ctx m slot cids mbi)
      as [ls mbl0] eqn:Href
  end.
  cbn [rc_changed] in H.
  match type of H with
  | (if ?b then _ else _) = _ => destruct b eqn:Hex; [ discriminate H | ]
  end.
  rewrite existsb_none_changed. split; [ exact H | ].
  intros mbl set g c code Hset Hin.
  rewrite (Hfst _ mbl mbi) in Hset.
  rewrite Href in Hset. cbn [fst] in Hset.
  apply lookup_not_mem.
  apply not_true_iff_false. intros Hmem.
  apply not_true_iff_false in Hex. apply Hex.
  apply existsb_exists. exists set. split; [ exact Hset | ].
  apply existsb_exists. exists (g, (c, code)).
  split; [ exact Hin | exact Hmem ].
Qed.

Lemma rewrite_rule_u (m : rewrite_metadata) (t : flambda_type)
    (spec : closure_rewrite) :
  rewrite_rule fx ctxu tenv m t = Rule_closure spec ->
  rewrite_rule fx ctx tenv m t = Rule_closure spec
  ∧ ∀ (slot : function_slot) (am : Alloc_mode.t)
      (fts : finite_map (Or_unknown.t function_type))
      (cts vsts : finite_map flambda_type) (ft : function_type)
      (mbl : must_be_local) (set : set_of_closures) (g : function_slot)
      (c : node) (code : Or_unknown.t code_id),
      Provers.meet_single_closures_entry tenv t
      = Some (Meet_shortcut.Known_result
                (slot, am, Closures_entry fts cts vsts, ft)) ->
      set ∈ fst (refine_sets_of_closures fx ctx m slot
                   (map (fun g => (g, entry_code_id
                                        (Closures_entry fts cts vsts) g))
                      (domain cts))
                   mbl) ->
      (g, (c, code)) ∈ set -> Keyed.lookup node_eqb c reprs = None.
Proof.
  unfold rewrite_rule. destruct (forgets m); [ discriminate | ].
  destruct (kind t); try discriminate.
  destruct (Provers.meet_single_closures_entry tenv t)
    as [[[[[slot am] [fts cts vsts]] ft] | | ] | ] eqn:Hmeet; try discriminate.
  intros H. destruct (closure_rule_u m slot am fts cts vsts _ spec H)
    as [H1 H2].
  split; [ exact H1 | ].
  intros slot' am' fts' cts' vsts' ft' mbl set g c code Hm' Hset Hin.
  injection Hm' as <- <- <- <- <- <-. exact (H2 mbl set g c code Hset Hin).
Qed.

(* Aliases. *)
Lemma rewrite_arbitrary_u_alias (fuel : nat) :
  rw_sound_u (rewrite_arbitrary_u fx ctxu tenv canon cm reprs fuel) ->
  rw_alias statics statics' valuation valuation' loose
    (rewrite_arbitrary_u fx ctxu tenv canon cm reprs fuel).
Proof.
  intros Hrw m t w Hal Ht Hsat.
  unfold is_alias in Hal.
  destruct (get_alias_opt t) as [s | ] eqn:Ha; [ | discriminate ].
  pose proof (proj1 (get_alias_satisfied _ _ w t s Ha) Hsat) as [Hs Hkt].
  destruct (proj2 Ht s (kind t) w (get_alias_in_aliases t s Ha) Hs)
    as [(c & ->) | (sym & ->)].
  - apply (Hrw m t (Value_const c) (Value_const c) Ht);
      [ apply rel_u_of_const | exact Hsat ].
  - destruct fuel as [ | fuel]; cbn [rewrite_arbitrary_u];
      [ exact (sat_unknown_of_kind _ _ _ _ _ _ t Hsat eq_refl) | ].
    rewrite Ha.
    destruct (Typing_env.get_canonical_simple_exn tenv
                (Some Name_mode.in_types) None s)
      as [[[x | sym' | c] | ] | ] eqn:Hcan;
      try exact (sat_unknown_of_kind _ _ _ _ _ _ t Hsat eq_refl).
    + destruct (fix_alias fx && forgets m);
        [ exact (sat_unknown_of_kind _ _ _ _ _ _ t Hsat eq_refl) | ].
      apply alias_satisfied. split; [ | exact Hkt ].
      change (value_of_name valuation' (canon (Name_var x) (kind t) m)
              = Some (Value_symbol sym)).
      rewrite (Hcopies s (Name_var x) (kind t) m Hcan). exact Hs.
    + destruct (fix_alias fx && forgets m);
        [ exact (sat_unknown_of_kind _ _ _ _ _ _ t Hsat eq_refl) | ].
      apply alias_satisfied. split; [ | exact Hkt ].
      change (value_of_name valuation' (canon (Name_symbol sym') (kind t) m)
              = Some (Value_symbol sym)).
      rewrite (Hcopies s (Name_symbol sym') (kind t) m Hcan). exact Hs.
    + exfalso.
      pose proof (canonical_eval tenv statics valuation Henv s (Const c) Hcan)
        as Hceq.
      rewrite Hs in Hceq. discriminate Hceq.
Qed.
(* [closure_sound], with changes, of a closure that does not change. *)
Lemma closure_sound_u (rw : rewrite_metadata -> flambda_type -> flambda_type)
    (m : rewrite_metadata) (t : flambda_type) (v v' : value)
    (spec : closure_rewrite) :
  rw_sound_u rw -> rw_alias statics statics' valuation valuation' loose rw ->
  type_in_fragment_with loose valuation t -> unchanged_ext m v v' ->
  type_satisfied statics valuation v t ->
  rewrite_rule fx ctxu tenv m t = Rule_closure spec ->
  type_satisfied statics' valuation' v' (rewrite_closure fx tenv rw spec t).
Proof.
  intros Hrw Hrwa Ht Hv Hsat Hrule_u.
  destruct (rewrite_rule_u m t spec Hrule_u) as [Hrule Hunch].
  pose proof Hrule as Hrule0.
  unfold rewrite_rule in Hrule.
  destruct (forgets m) eqn:Hm; [ discriminate | ].
  destruct (kind t); try discriminate.
  destruct (Provers.meet_single_closures_entry tenv t)
    as [[[[[slot am] entry] ft] | | ] | ] eqn:Hmeet; try discriminate.
  destruct (meet_closures_head tenv t slot am entry ft Hmeet)
    as (e & known & isn & He & Hd & Hsingle).
  destruct (closure_of_type tenv statics valuation Henv t e known am isn slot
              entry v He Hd Hsingle Hsat)
    as [-> | (fdecls & vs & case & Hcis & Hl & Hent & Hcase)].
  { rewrite (rel_u_const m Null v' (or_introl Hv)).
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
  destruct (closure_rebuilt_view_u m v v' slot fdecls vs Hm Hv Hcis)
    as (sites & vs' & Hcis' & Hdesc & Hsites & Hslots & _ & Hproj).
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
  destruct (closure_rule_inv fx is_local F T sets m slot am fts cts vsts _ spec
              Hrule)
    as (mbl0 & mbl & local_sets & first & rest & vsr & fsr
        & Hr & Hmem & Hf & Hspec).
  pose proof (refine_keeps fx Hfix_refine is_local F T sets Hleast m slot _
                mbl0 S0 (sites slot) Hm Hdesc Hself HS0 Hat_slot HS0slot
                Hcodes) as HS0loc.
  pose proof HS0loc as HS0ref.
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
                ∧ lookup w vs' = Some x' ∧ RC x from x').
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
    exact (follow_field_for_set_some is_local F T Hleast sets nodes0 w from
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
                ∧ lookup w vs' = Some x' ∧ RC x from x'
                ∧ metadata_at sol mw from).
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
    split; [ exact Hrv | ].
    intros a Ha Hha. apply Hdm.
    exact (follow_field_for_set_at is_local F T Hleast sets nodes0 w from m0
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
          assert (Hdg : describes sol mg (sites g)).
          { destruct (Hcov_f g (mg, erase) Hgf) as (pe & Hpe & Hdp).
            apply Hdp. rewrite (Hfsl_md g pe Hpe), (Hat_g g Hgd).
            reflexivity. }
          apply (Hrw mg tyg c closure' Hfrg); [ | exact Hsc ].
          left. right. right. exists sites, g.
          split; [ exact (Hcu Hlo mg Hdg) | ].
          destruct (proj1 (is_bound_lookup g S0) (HS0b g Hgd))
            as [[cg codeg] HlS0g].
          pose proof (lookup_in g (cg, codeg) S0 HlS0g) as HinS0g.
          rewrite <- (proj2 (HS0in g cg codeg HinS0g)).
          exact (Hunch slot am fts cts vsts ft mbl0 S0 g cg codeg eq_refl
                   HS0ref HinS0g).
      + intros w ty' contents Hw Hcont.
        rewrite lookup_map_keys in Hw.
        destruct (lookup w vsr) as [mw | ] eqn:Hwv; [ | discriminate Hw ].
        apply some_inj in Hw. cbn [fst snd] in Hw. subst ty'.
        destruct (Hvs_kept w mw Hwv)
          as (ty & x & from & x' & Hty & Hx & Hx' & Hrv & Hatf).
        rewrite Hx' in Hcont. injection Hcont as <-.
        rewrite (destructure_env_var e known am isn slot fts cts vsts w Hd
                   Hsingle), Hty.
        apply (Hrw mw ty x x').
        * exact (Hvsf w ty (lookup_in w ty vsts Hty)).
        * exact (rel_of_rc mw from x x' Hrv Hatf).
        * exact (Hvsts_sat w ty x Hty Hx). }
  destruct (fix_null fx && expanded_maybe_null tenv t); [ | exact Hty' ].
  unfold at_least_this_closure, create_closures, non_null_value in Hty' |- *.
  apply maybe_null_of_not_null. exact Hty'.
Qed.

(* The lookup of a map whose keys are renamed injectively. *)
Lemma lookup_rename {A B : Type} (h : positive -> positive)
    (a : positive * A -> B) (l : list (positive * A)) (k : positive) :
  (∀ g1 g2 : positive,
     g1 ∈ map fst l -> g2 ∈ map fst l -> h g1 = h g2 -> g1 = g2) ->
  k ∈ map fst l ->
  lookup (h k) (map (fun p => (h (fst p), a p)) l)
  = option_map (fun x => a (k, x)) (lookup k l).
Proof.
  induction l as [ | [k' x'] l IH]; intros Hinj Hk; [ destruct Hk | ].
  cbn [map fst lookup].
  destruct (Pos.eqb_spec k k') as [-> | Hne].
  - rewrite Pos.eqb_refl. reflexivity.
  - destruct Hk as [Hk | Hk]; [ cbn in Hk; congruence | ].
    destruct (Pos.eqb_spec (h k) (h k')) as [Heq | Hne'].
    + exfalso. apply Hne. apply Hinj;
        [ right; exact Hk | left; reflexivity | exact Heq ].
    + apply IH; [ | exact Hk ]. intros g1 g2 H1 H2. apply Hinj;
        right; assumption.
Qed.

Lemma lookup_nth {A : Type} (g : positive) (s : A)
    (l : list (positive * A)) :
  lookup g l = Some s -> ∃ i : nat, nth_error l i = Some (g, s).
Proof.
  induction l as [ | [k a] l IH]; cbn [lookup]; [ discriminate | ].
  destruct (Pos.eqb_spec g k) as [-> | _].
  - intros [= ->]. exists 0. reflexivity.
  - intros H. destruct (IH H) as [i Hi]. exists (S i). exact Hi.
Qed.

Lemma rename_decls_map (r : U.closure_repr)
    (decls : list (function_slot * code_id)) :
  U.rename_function_decls r decls
  = map (fun p => (U.rename_function_slot r (fst p), snd p)) decls.
Proof.
  unfold U.rename_function_decls. apply map_ext. intros [g id]. reflexivity.
Qed.

(* The renaming of the function slots is injective on those it renames. *)
Lemma rename_inj (r : U.closure_repr) (g1 g2 : function_slot) :
  NoDup (map snd (U.cr_function_slots r)) ->
  is_bound g1 (U.cr_function_slots r) = true ->
  is_bound g2 (U.cr_function_slots r) = true ->
  U.rename_function_slot r g1 = U.rename_function_slot r g2 -> g1 = g2.
Proof.
  intros Hnd H1 H2. unfold U.rename_function_slot.
  destruct (proj1 (is_bound_lookup _ _) H1) as [s1 Hl1].
  destruct (proj1 (is_bound_lookup _ _) H2) as [s2 Hl2].
  rewrite Hl1, Hl2. intros <-.
  destruct (lookup_nth g1 s1 _ Hl1) as [i1 Hi1].
  destruct (lookup_nth g2 s1 _ Hl2) as [i2 Hi2].
  assert (Hs1 : nth_error (map snd (U.cr_function_slots r)) i1 = Some s1)
    by exact (map_nth_error snd i1 _ Hi1).
  assert (Hs2 : nth_error (map snd (U.cr_function_slots r)) i2 = Some s1)
    by exact (map_nth_error snd i2 _ Hi2).
  assert (Hlt : i1 < length (map snd (U.cr_function_slots r))).
  { apply nth_error_Some. rewrite Hs1. discriminate. }
  pose proof (proj1 (NoDup_nth_error _) Hnd i1 i2 Hlt
                (eq_trans Hs1 (eq_sym Hs2))) as <-.
  rewrite Hi1 in Hi2. injection Hi2 as ->. reflexivity.
Qed.

Lemma same_names_of_in {A B : Type} (l1 : finite_map A) (l2 : finite_map B)
    :
  (∀ x : positive, x ∈ map fst l1 <-> x ∈ map fst l2) ->
  same_names (domain l1) (domain l2).
Proof.
  intros H x. unfold domain. rewrite !among_dedup.
  destruct (among x (map fst l1)) eqn:H1;
    destruct (among x (map fst l2)) eqn:H2; try reflexivity.
  - apply among_In in H1. apply H in H1. apply among_In in H1. congruence.
  - apply among_In in H2. apply H in H2. apply among_In in H2. congruence.
Qed.

Lemma bound_in_fst {A : Type} (g : positive) (l : list (positive * A)) :
  g ∈ map fst l -> is_bound g l = true.
Proof. intros H. rewrite is_bound_among. apply among_In. exact H. Qed.

Lemma fst_of_bound {A : Type} (g : positive) (l : list (positive * A)) :
  is_bound g l = true -> g ∈ map fst l.
Proof. intros H. rewrite is_bound_among in H. apply among_In. exact H. Qed.

(* The type that the rewriting gives an unknown type. *)
Lemma rewrite_u_unknown (fuel : nat) (m : rewrite_metadata)
    (k : flambda_kind) (w : value) :
  kind_of_value w = k ->
  type_satisfied statics' valuation' w
    (rewrite_arbitrary_u fx ctxu tenv canon cm reprs fuel m (unknown k)).
Proof.
  intros Hk.
  assert (Hu : type_satisfied statics' valuation' w (unknown k))
    by (apply unknown_satisfied; exact Hk).
  destruct fuel as [ | [ | fuel]]; cbn [rewrite_arbitrary_u rewrite_u];
    destruct k as [ | [] | | ]; try exact Hu;
    unfold changed_rule, rewrite_rule; destruct (forgets m); try exact Hu;
    cbn; try exact Hu.
Qed.

Lemma Forall2_map_l {A B C : Type} (Q : A -> C -> Prop) (R : B -> C -> Prop)
    (h : A -> B) :
  (∀ (a : A) (c : C), Q a c -> R (h a) c) ->
  ∀ (l : list A) (xs : list C), Forall2 Q l xs -> Forall2 R (map h l) xs.
Proof. intros Hqr l xs H. induction H; constructor; auto. Qed.

(* The new value slots of a closure whose set changes: the closure is
   [v] of the type [t], of the case [slot0] of the closures [known], the
   closures of its set [cl] being its allocations [sites]. *)
Section Slots.

Variable rw : rewrite_metadata -> flambda_type -> flambda_type.
Hypothesis Hrw : rw_sound_u rw.
Hypothesis Hrwu : ∀ (m0 : rewrite_metadata) (k : flambda_kind) (w : value),
  kind_of_value w = k ->
  type_satisfied statics' valuation' w (rw m0 (unknown k)).

Variable t : flambda_type.
Variable e0 : Expanded_type.t.
Variable known : finite_map row_like_closures_case.
Variable am0 : Alloc_mode.t.
Variable isn : is_null.
Variable slot0 : function_slot.
Variable id0 : code_id.
Variable fts : finite_map (Or_unknown.t function_type).
Variables cts vsts : finite_map flambda_type.
Variable fdecls : list (function_slot * code_id).
Variables vs vs_mid : list (value_slot * value).
Variable sites : function_slot -> node.
Variable cl : list node.

Hypothesis He : expand_head tenv t = Some e0.
Hypothesis Hd :
  Expanded_type.descr e0
  = Ok (Expanded_type.Head_value
          (Head_of_kind_value
             (Ok (Closures (Row_like_for_closures known) am0)) isn)).
Hypothesis Hsingle :
  single_closures_entry
    (row_like_for_closures_get_single_tag (Row_like_for_closures known))
  = Some (slot0, Closures_entry fts cts vsts).
Hypothesis Hvsf : ∀ (w : value_slot) (ty : flambda_type),
  (w, ty) ∈ vsts -> type_in_fragment_with loose valuation ty.
Hypothesis Hvb : ∀ (w : value_slot) (ty : flambda_type),
  lookup w vsts = Some ty -> is_bound w vs = true.
Hypothesis Hvsat : ∀ (w : value_slot) (ty : flambda_type) (x : value),
  lookup w vsts = Some ty -> lookup w vs = Some x ->
  type_satisfied statics valuation x ty.
Hypothesis Hl0 : lookup slot0 fdecls = Some id0.
Hypothesis Hsites : set_sites G fdecls sites.
Hypothesis Hslots :
  for_all_bindings
    (value_slot_rebuilt G sol RC fdecls sites vs_mid) vs.
Hypothesis Hcl : ∀ b : node,
  b ∈ cl <-> ∃ g : function_slot, is_bound g fdecls = true ∧ b = sites g.

Local Abbreviation reads := (U.get_fields_of_constructors F T is_local cl).

Definition slot_leaf_type (l : unboxed_leaf) : flambda_type :=
  let '(path, k, m) := l in
  match m with
  | None => unknown k
  | Some m => rw m (destructure_path tenv path t)
  end.

Definition slot_rel (pk : list field * flambda_kind) (x' : value) : Prop :=
  slot_value_at_path vs_mid (fst pk) = Some x' ∧ kind_of_value x' = snd pk.

Lemma site_in_cl : sites slot0 ∈ cl.
Proof.
  apply Hcl. exists slot0.
  split; [ unfold is_bound; rewrite Hl0; reflexivity | reflexivity ].
Qed.

(* A value slot read from the closures of the set is used: they hold it
   at one node, where the rebuild has it. *)
Lemma slot_read (w : value_slot) (use : U.field_use) (x : value) :
  (Field_value_slot w, use) ∈ reads -> lookup w vs = Some x ->
  ∃ (from : node) (x' : value),
    (∀ c : node, c ∈ cl -> g_constructor G c (Field_value_slot w) from)
    ∧ s_has_usage sol from = true
    ∧ lookup w vs_mid = Some x' ∧ RC x from x'.
Proof.
  intros Hin Hx.
  destruct (gfoc_used is_local F T sets Hleast cl _ use Hin)
    as (c & Hcin & Hfu).
  apply Hcl in Hcin as (g & Hg & ->).
  destruct (proj1 (is_bound_lookup g fdecls) Hg) as [idg Hlg].
  pose proof (proj1 (for_all_bindings_lookup _ _ _) Hslots w x Hx) as Hvr.
  destruct (Hvr g idg Hlg Hfu) as (from & x' & Hheld & _ & Hhu & Hlx & Hrv).
  exists from, x'.
  split; [ | split; [ exact Hhu | split; [ exact Hlx | exact Hrv ] ] ].
  intros c' Hc'. apply Hcl in Hc' as (g' & Hg' & ->).
  destruct (proj1 (is_bound_lookup g' fdecls) Hg') as [idg' Hlg'].
  exact (proj2 (Hheld g' idg' Hlg' from) eq_refl).
Qed.

Lemma slot_type (w : value_slot) :
  destructure_field (Field_value_slot w) (expand_head tenv t)
  = match lookup w vsts with
    | Some ty => ty
    | None => unknown Value
    end.
Proof.
  rewrite He. exact (destructure_value_slot e0 known am0 isn slot0 fts cts
                       vsts w Hd Hsingle).
Qed.

(* A new value slot that is the old one. *)
Lemma slot_leaf_sound (w : value_slot) (use : U.field_use) (x' : value) :
  (Field_value_slot w, use) ∈ reads ->
  lookup w vs_mid = Some x' -> kind_of_value x' = Value ->
  type_satisfied statics' valuation' x'
    (rw (pattern_metadata ctx
           (get_single_field_source ctx (sites slot0) (Field_value_slot w))
           use)
       (destructure_path tenv [Field_value_slot w] t)).
Proof.
  intros Hin Hx' Hk. cbn [destructure_path]. rewrite slot_type.
  destruct (lookup w vsts) as [ty | ] eqn:Hty;
    [ | exact (Hrwu _ Value x' Hk) ].
  destruct (proj1 (is_bound_lookup w vs) (Hvb w ty Hty)) as [x Hx].
  destruct (slot_read w use x Hin Hx) as (from & x'' & Hheld & Hhu & Hlx & Hrv).
  rewrite Hx' in Hlx. injection Hlx as <-.
  apply (Hrw _ ty x x' (Hvsf w ty (lookup_in _ _ _ Hty)));
    [ | exact (Hvsat w ty x Hty Hx) ].
  apply (rel_of_rc _ from x x' Hrv).
  exact (gfoc_metadata_at is_local F T sets Hleast cl (sites slot0) from _ use
           Hheld site_in_cl Hin).
Qed.

Lemma rw_held (m : rewrite_metadata) (t0 : flambda_type) (v v' : value) :
  type_in_fragment_with loose valuation t0 ->
  (∃ c : const, v = Value_const c ∧ v' = v)
  ∨ (∃ from : node, RC v from v' ∧ metadata_at sol m from) ->
  type_satisfied statics valuation v t0 ->
  type_satisfied statics' valuation' v' (rw m t0).
Proof.
  intros Ht0 [Hcst | (from & Hrv & Hat)] Hsat;
    apply (Hrw m t0 v v' Ht0); try exact Hsat.
  - left. left. exact Hcst.
  - exact (rel_of_rc m from v v' Hrv Hat).
Qed.

(* A value slot unboxed in turn. *)
Lemma slot_nested_sound (w : value_slot) (nested : U.unboxed_fields)
    (flow_to : list node) (s : node) (xs : list value) :
  (Field_value_slot w, U.Use_known flow_to) ∈ reads ->
  get_single_field_source ctx (sites slot0) (Field_value_slot w)
  = Field_one_source s ->
  (∃ (dominated : list (node * node)) (to_unbox : list node) (e : expr),
     cm = U.bound_code_my_closures e
     ∧ block_fields_of_one_kind G
     ∧ UCS.check_unboxed_uses F T
         (fst (U.unit_unboxed_fields F T dominated to_unbox e))
       = true
     ∧ forallb (U.has_to_be_unboxed dominated to_unbox) flow_to = true
     ∧ mk_shape F T dominated to_unbox e (get_direct_usages ctx flow_to)
         nested) ->
  Forall2 slot_rel
    (map (fun pk => (Field_value_slot w :: fst pk, snd pk))
       (unboxed_field_paths Value (U.Unboxed nested)))
    xs ->
  Forall2 (fun l x' => type_satisfied statics' valuation' x' (slot_leaf_type l))
    (map (fun l => let '(p, k, m) := l in (Field_value_slot w :: p, k, m))
       (unboxed_leaves ctx cm Value (get_direct_usages ctx flow_to) s
          (U.Unboxed nested)))
    xs.
Proof.
  intros Hin Hsrc (dominated & to_unbox & e & Hcm & Hkinds & Huses & Hall
                   & Hshape) Hp.
  pose proof (unboxed_leaves_paths ctx cm (U.Unboxed nested) Value
                (get_direct_usages ctx flow_to) s) as HLP.
  set (L := unboxed_leaves ctx cm Value (get_direct_usages ctx flow_to) s
              (U.Unboxed nested)) in *.
  set (P := unboxed_field_paths Value (U.Unboxed nested)) in *.
  destruct (lookup w vs_mid) as [y_mid | ] eqn:Hym.
  2: { destruct P as [ | pk P'] eqn:HP.
       - inversion Hp; subst. apply map_eq_nil in HLP. rewrite HLP.
         constructor.
       - inversion Hp as [ | pk0 x0 P0 xs0 [Hv _] _]; subst.
         cbn [fst slot_value_at_path] in Hv. rewrite Hym in Hv.
         discriminate Hv. }
  assert (HF : Forall2 (leaf_value_rel y_mid) P xs).
  { clear - Hp Hym. revert xs Hp. induction P as [ | pk P IH]; intros xs Hp;
      inversion Hp as [ | pk0 x0 P0 xs0 [Hv Hk] Hp']; subst; constructor.
    - cbn [fst slot_value_at_path] in Hv. rewrite Hym in Hv.
      split; [ exact Hv | exact Hk ].
    - exact (IH _ Hp'). }
  clear Hp.
  destruct (lookup w vs) as [y | ] eqn:Hy.
  - destruct (slot_read w _ y Hin Hy) as (from & y' & Hheld & Hhu & Hly & Hrv).
    rewrite Hym in Hly. injection Hly as <-.
    assert (Hty : ty_ok tenv statics valuation loose y
                    (destructure_field (Field_value_slot w)
                       (expand_head tenv t))).
    { rewrite slot_type. destruct (lookup w vsts) as [ty | ] eqn:Hvt.
      - apply (ty_ok_of tenv statics valuation loose Hfrag y ty
                 (Hvsf w ty (lookup_in _ _ _ Hvt))).
        left. exact (Hvsat w ty y Hvt Hy).
      - apply (ty_ok_of tenv statics valuation loose Hfrag y (unknown Value)
                 (unknown_fragment valuation Value)).
        right. exists Value. reflexivity. }
    pose proof (gfoc_level is_local F T sets Hleast dominated to_unbox e cl
                  (sites slot0) from s (Field_value_slot w) flow_to Hheld
                  site_in_cl Hhu Hsrc Hin Hall) as Hlevel.
    pose proof (leaves_sound_rc is_local F T sets tenv statics statics'
                  valuation valuation' loose dominated to_unbox e reprs RC HRC
                  Hleast Hlocal Hkinds Henv Hfrag Huses rw (fun k => unknown k)
                  (fun k w' Hk => ltac:(apply unknown_satisfied; exact Hk))
                  rw_held (U.Unboxed nested)) as H.
    cbn beta iota in H.
    specialize (H Value (get_direct_usages ctx flow_to) s from y y_mid _ xs
                  Hlevel Hshape Hrv Hty HF).
    rewrite <- Hcm in H.
    refine (Forall2_map_l _ _ _ _ _ _ H).
    intros [[p k] [m | ]] x' Hl; exact Hl.
  - assert (Hvt : lookup w vsts = None).
    { destruct (lookup w vsts) as [ty | ] eqn:Hvt; [ | reflexivity ].
      pose proof (Hvb w ty Hvt) as Hb. unfold is_bound in Hb.
      rewrite Hy in Hb. discriminate Hb. }
    rewrite <- HLP in HF. apply Forall2_strip in HF. rewrite HLP in HF.
    refine (Forall2_map_l _ _ _ _ _ _ HF).
    intros [[p k] [m | ]] x' [Hmem [Hv Hk]]; cbn [slot_leaf_type].
    + cbn [destructure_path]. rewrite slot_type, Hvt.
      rewrite (destructure_path_unknown tenv (U.Unboxed nested) Value p k
                 y_mid x' Hmem Hv).
      exact (Hrwu m k x' Hk).
    + apply unknown_satisfied. exact Hk.
Qed.

(* The leaves with no variable. *)
Lemma slot_forgotten (f : field) (u : U.unboxed_field) (xs : list value) :
  Forall2 slot_rel
    (map (fun pk => (f :: fst pk, snd pk))
       (unboxed_field_paths (U.field_kind f) u))
    xs ->
  Forall2 (fun l x' => type_satisfied statics' valuation' x' (slot_leaf_type l))
    (forgotten_leaves f u) xs.
Proof.
  unfold forgotten_leaves. intros H.
  remember (map (fun pk => (f :: fst pk, snd pk))
              (unboxed_field_paths (U.field_kind f) u)) as P eqn:HP.
  assert (HPm : map (fun pk => (f :: fst pk, snd pk, @None rewrite_metadata))
                  (unboxed_field_paths (U.field_kind f) u)
                = map (fun pk => (fst pk, snd pk, None)) P).
  { rewrite HP, map_map. reflexivity. }
  rewrite HPm. clear HP HPm.
  induction H as [ | pk x' P xs [_ Hk] _ IH]; constructor; [ | exact IH ].
  cbn [slot_leaf_type]. apply unknown_satisfied. exact Hk.
Qed.

(* The fields of the representation, one by one. *)
Lemma slot_fields_sound (fg : bool) :
  ∀ (fields : U.unboxed_fields) (xs : list value),
    (∀ (f : field) (nested : U.unboxed_fields) (flow_to : list node),
       (f, U.Unboxed nested) ∈ fields ->
       (f, U.Use_known flow_to) ∈ reads ->
       ∃ (dominated : list (node * node)) (to_unbox : list node) (e : expr),
         cm = U.bound_code_my_closures e
         ∧ block_fields_of_one_kind G
         ∧ UCS.check_unboxed_uses F T
             (fst (U.unit_unboxed_fields F T dominated to_unbox e))
           = true
         ∧ forallb (U.has_to_be_unboxed dominated to_unbox) flow_to = true
         ∧ mk_shape F T dominated to_unbox e
             (get_direct_usages (plain_context is_local F T []) flow_to)
             nested) ->
    Forall2 slot_rel (unboxed_field_paths Value (U.Unboxed fields)) xs ->
    Forall2
      (fun l x' => type_satisfied statics' valuation' x' (slot_leaf_type l))
      (flat_map (changed_field_leaves ctx cm (sites slot0) reads fg) fields)
      xs.
Proof.
  induction fields as [ | [f u] fields IH]; intros xs Hnest Hp.
  { inversion Hp. constructor. }
  change (unboxed_field_paths Value (U.Unboxed ((f, u) :: fields)))
    with (map (fun pk => (f :: fst pk, snd pk))
            (unboxed_field_paths (U.field_kind f) u)
          ++ unboxed_field_paths Value (U.Unboxed fields)) in Hp.
  change (flat_map (changed_field_leaves ctx cm (sites slot0) reads fg)
            ((f, u) :: fields))
    with (changed_field_leaves ctx cm (sites slot0) reads fg (f, u)
          ++ flat_map (changed_field_leaves ctx cm (sites slot0) reads fg)
               fields).
  apply Forall2_app_inv_l in Hp as (xs1 & xs2 & Hp1 & Hp2 & ->).
  apply Forall2_app.
  2: { apply IH; [ | exact Hp2 ].
       intros f' n' ft H. exact (Hnest f' n' ft (or_intror H)). }
  pose proof (slot_forgotten f u xs1 Hp1) as Hforgot.
  unfold changed_field_leaves.
  destruct (Keyed.lookup field_eqb f reads) as [use | ] eqn:Hlk;
    [ | exact Hforgot ].
  apply (keyed_lookup_in field_eqb URP.field_eqb_decides) in Hlk.
  destruct fg; [ exact Hforgot | ]. cbv zeta.
  destruct u as [v | nested].
  - cbn [unboxed_field_paths map fst snd] in Hp1.
    inversion Hp1 as [ | pk x' P xs' [Hv Hk] Hnil]; subst.
    inversion Hnil; subst.
    destruct f as [ | w | | | | | | | ];
      cbn [fst slot_value_at_path] in Hv; try discriminate Hv.
    destruct (lookup w vs_mid) as [x0 | ] eqn:Hx; [ | discriminate Hv ].
    cbn [value_at_path] in Hv. injection Hv as ->.
    constructor; [ | constructor ].
    exact (slot_leaf_sound w use x' Hlk Hx Hk).
  - destruct use as [ | flow_to]; [ exact Hforgot | ].
    destruct (get_single_field_source ctx (sites slot0) f) as [ | s | ]
      eqn:Hsrc; try exact Hforgot.
    destruct xs1 as [ | x0 xs1].
    { inversion Hp1 as [Hnil | ]. symmetry in Hnil.
      apply map_eq_nil in Hnil.
      change (unboxed_field_paths (U.field_kind f) (U.Unboxed nested) = [])
        in Hnil.
      pose proof (unboxed_leaves_paths ctx cm (U.Unboxed nested)
                    (U.field_kind f) (get_direct_usages ctx flow_to) s)
        as Hstrip.
      rewrite Hnil in Hstrip. apply map_eq_nil in Hstrip.
      rewrite Hstrip. constructor. }
    destruct (unboxed_field_paths (U.field_kind f) (U.Unboxed nested))
      as [ | [p0 k0] P] eqn:Hpaths; [ inversion Hp1 | ].
    inversion Hp1 as [ | pk w' P' ws' [Hv0 _] _]; subst.
    destruct f as [ | w | | | | | | | ];
      cbn [fst slot_value_at_path] in Hv0; try discriminate Hv0.
    rewrite <- Hpaths in Hp1.
    exact (slot_nested_sound w nested flow_to s (x0 :: xs1) Hlk Hsrc
             (Hnest _ nested flow_to (or_introl eq_refl) Hlk) Hp1).
Qed.

(* The new value slots, of the leaves of the representation [r], and the
   value slots [vs'] of the closure of the third run. *)
Lemma changed_slots_sound (r : U.closure_repr)
    (vs' : list (value_slot * value)) :
  repr_leaves_ok is_local F T cm cl (U.cr_fields r) ->
  map fst vs' = map fst (U.fields_leaves (U.cr_fields r)) ->
  Forall2 slot_rel (UCS.fields_paths (U.cr_fields r)) (map snd vs') ->
  same_names
    (domain
       (map
          (fun q : unboxed_leaf * (variable * flambda_kind) =>
             let '((path, k, m), (slot', _)) := q in
             (slot',
              match m with
              | None => unknown k
              | Some m => rw m (destructure_path tenv path t)
              end))
          (combine (changed_leaves ctxu cm (sites slot0) reads (U.cr_fields r))
             (U.fields_leaves (U.cr_fields r)))))
    (domain vs')
  ∧ ∀ (w : value_slot) (ty : flambda_type) (x' : value),
      lookup w
        (map
           (fun q : unboxed_leaf * (variable * flambda_kind) =>
              let '((path, k, m), (slot', _)) := q in
              (slot',
               match m with
               | None => unknown k
               | Some m => rw m (destructure_path tenv path t)
               end))
           (combine
              (changed_leaves ctxu cm (sites slot0) reads (U.cr_fields r))
              (U.fields_leaves (U.cr_fields r))))
      = Some ty ->
      lookup w vs' = Some x' -> type_satisfied statics' valuation' x' ty.
Proof.
  intros [HR1 HR2] Hdom Hfor.
  set (fields := U.cr_fields r) in *.
  set (L := changed_leaves ctxu cm (sites slot0) reads fields).
  assert (Hvst :
            map
              (fun q : unboxed_leaf * (variable * flambda_kind) =>
                 let '((path, k, m), (slot', _)) := q in
                 (slot',
                  match m with
                  | None => unknown k
                  | Some m => rw m (destructure_path tenv path t)
                  end))
              (combine L (U.fields_leaves fields))
            = map (fun q => (fst (snd q), slot_leaf_type (fst q)))
                (combine L (U.fields_leaves fields))).
  { apply map_ext. intros [[[p k] m] [s kk]]. reflexivity. }
  rewrite Hvst.
  assert (HL : map (fun l => let '(p, k, _) := l in (p, k)) L
               = UCS.fields_paths fields
               ∧ Forall2
                   (fun l x' =>
                      type_satisfied statics' valuation' x' (slot_leaf_type l))
                   L (map snd vs')).
  { unfold L. rewrite changed_leaves_eq.
    destruct fields as [ | f0 fields0] eqn:Hf.
    - cbn. inversion Hfor. split; [ reflexivity | constructor ].
    - assert (Hne : classify_field_map
                      (filter (fun f => Keyed.is_bound field_eqb f reads)
                         (map fst (f0 :: fields0)))
                    <> Class_empty).
      { destruct (HR1 ltac:(discriminate)) as (f & Hf' & Hb).
        destruct (filter (fun f => Keyed.is_bound field_eqb f reads)
                    (map fst (f0 :: fields0)))
          as [ | f1 l1] eqn:Hfl; [ | apply classify_cons_not_empty ].
        exfalso. assert (Hin : f ∈ filter (fun f => Keyed.is_bound field_eqb
                                                       f reads)
                                   (map fst (f0 :: fields0)))
          by (apply filter_In; auto).
        rewrite Hfl in Hin. destruct Hin. }
      destruct (classify_field_map _) eqn:Hcls; [ contradiction | .. ];
        (split; [ apply changed_field_leaves_paths
                | apply slot_fields_sound; [ exact HR2 | exact Hfor ] ]). }
  destruct HL as [HLP HLF].
  assert (Hlen : length L = length (U.fields_leaves fields)).
  { rewrite (Forall2_length
               (FlambdaReaperUnboxingRefinesCallsSimProofs.fields_leaves_paths
                  fields)).
    rewrite <- HLP. symmetry. apply length_map. }
  destruct (combine_lookup (fun x' ty => type_satisfied statics' valuation' x'
                                           ty)
              slot_leaf_type L (U.fields_leaves fields) vs' Hlen Hdom HLF)
    as [Hkeys Hlk].
  split; [ | exact Hlk ].
  intros x. unfold domain. f_equal. f_equal. exact Hkeys.
Qed.

End Slots.

(* The closure symbols at their new function slots, for a renaming
   injective on their function slots. *)
Lemma lookup_rename_symbols (r : U.closure_repr)
    (csyms : list (function_slot * symbol)) (g : function_slot) :
  (∀ g1 g2 : function_slot,
     g1 ∈ map fst csyms -> g2 ∈ map fst csyms ->
     U.rename_function_slot r g1 = U.rename_function_slot r g2 -> g1 = g2) ->
  g ∈ map fst csyms ->
  lookup (U.rename_function_slot r g) (rename_closure_symbols r csyms)
  = lookup g csyms.
Proof.
  intros Hinj Hg.
  assert (E : rename_closure_symbols r csyms
              = map (fun p => (U.rename_function_slot r (fst p), snd p))
                  csyms).
  { unfold rename_closure_symbols. apply map_ext. intros [h s]. reflexivity. }
  rewrite E.
  etransitivity;
    [ exact (lookup_rename (U.rename_function_slot r) snd csyms g Hinj Hg)
    | ].
  destruct (lookup g csyms); reflexivity.
Qed.

(* The closure in the first run of a pair that changes. *)
Lemma changed_pair_in_set (r : U.closure_repr) (slot : function_slot)
    (fdecls : list (function_slot * code_id))
    (vs vs_mid : list (value_slot * value)) (v v' : value) :
  changed_pair r slot fdecls vs vs_mid v v' -> is_bound slot fdecls = true ->
  closure_in_set statics v = Some (slot, fdecls, vs).
Proof.
  intros Hp Hb. destruct (proj1 (is_bound_lookup slot fdecls) Hb) as [id Hl].
  destruct Hp as [[-> _] | (csyms & s & vs' & -> & _ & Hs & _ & _ & Hall)];
    cbn [closure_in_set].
  - rewrite Hl. reflexivity.
  - destruct (Hall slot s Hs) as [H1 _]. rewrite H1, Hl. reflexivity.
Qed.

(* What the third run has for a closure that changes, made by a [Let] or
   of a static set, the renaming of the function slots of the set being
   injective: the closure in the new representation, with the new value
   slots [vs']; at the new slot of each function slot [g] of the set, the
   closure of the first run at [g], in the representation of the closure
   there, which has the fields and the function slots of [r]. *)
Lemma changed_pair_view (r : U.closure_repr) (slot : function_slot)
    (fdecls : list (function_slot * code_id))
    (vs vs_mid : list (value_slot * value)) (v v' : value) :
  changed_pair r slot fdecls vs vs_mid v v' ->
  is_bound slot fdecls = true ->
  (∀ g1 g2 : function_slot,
     g1 ∈ map fst fdecls -> g2 ∈ map fst fdecls ->
     U.rename_function_slot r g1 = U.rename_function_slot r g2 -> g1 = g2) ->
  ∃ vs' : list (value_slot * value),
    changed_closure_rebuilt r (Value_closure_of_set slot fdecls vs_mid)
      (Value_closure_of_set (U.current_slot r)
         (U.rename_function_decls r fdecls) vs')
    ∧ closure_in_set statics' v'
      = Some (U.rename_function_slot r slot,
              U.rename_function_decls r fdecls, vs')
    ∧ ∀ (g : function_slot) (c' : value),
        is_bound g fdecls = true ->
        project_function_slot statics' (U.rename_function_slot r slot)
          (U.rename_function_slot r g) v'
        = Some c' ->
        ∃ c : value,
          project_function_slot statics slot g v = Some c
          ∧ kind_of_value c' = Value
          ∧ ∀ rg : U.closure_repr,
              U.cr_current rg = g -> U.cr_fields rg = U.cr_fields r ->
              U.cr_function_slots rg = U.cr_function_slots r ->
              changed_pair rg g fdecls vs vs_mid c c'.
Proof.
  intros Hp Hb Hinj.
  destruct (proj1 (is_bound_lookup slot fdecls) Hb) as [id Hl].
  assert (Hlren : ∀ g : function_slot,
             g ∈ map fst fdecls ->
             lookup (U.rename_function_slot r g)
               (U.rename_function_decls r fdecls)
             = lookup g fdecls).
  { intros g Hg. rewrite rename_decls_map.
    pose proof (lookup_rename (U.rename_function_slot r) snd fdecls g Hinj Hg)
      as E.
    etransitivity; [ exact E | ]. destruct (lookup g fdecls); reflexivity. }
  assert (Hform :
            ∃ vs' : list (value_slot * value),
              changed_closure_rebuilt r
                (Value_closure_of_set slot fdecls vs_mid)
                (Value_closure_of_set (U.current_slot r)
                   (U.rename_function_decls r fdecls) vs')
              ∧ ((v = Value_closure_of_set slot fdecls vs
                  ∧ v' = Value_closure_of_set (U.current_slot r)
                           (U.rename_function_decls r fdecls) vs')
                 ∨ ∃ (csyms : list (function_slot * symbol)) (s : symbol),
                     v = Value_symbol s ∧ v' = Value_symbol s
                     ∧ map fst csyms = map fst fdecls
                     ∧ lookup slot csyms = Some s
                     ∧ ∀ (g : function_slot) (s_g : symbol),
                         lookup g csyms = Some s_g ->
                         lookup s_g (static_values statics)
                         = Some (Static_closure_of_set g csyms fdecls vs)
                         ∧ lookup s_g (static_values statics')
                           = Some
                               (Static_closure_of_set
                                  (U.rename_function_slot r g)
                                  (rename_closure_symbols r csyms)
                                  (U.rename_function_decls r fdecls) vs'))).
  { destruct Hp as [[-> Hcr] | (csyms & s & vs' & -> & -> & Hs & Hfst & Hcr
                                & Hall)].
    - pose proof Hcr as Hcr0.
      destruct Hcr0 as (d & a & vs' & Heq1 & Hv'eq & _).
      injection Heq1 as _ <- <-. subst v'.
      exists vs'. split; [ exact Hcr | left; split; reflexivity ].
    - exists vs'. split; [ exact Hcr | right ].
      exists csyms, s.
      split; [ reflexivity | split; [ reflexivity | ] ].
      split; [ exact Hfst | split; [ exact Hs | exact Hall ] ]. }
  destruct Hform as (vs' & Hcr & Hform).
  pose proof Hcr as Hcr0.
  destruct Hcr0 as (d & a & b & Heq1 & Heq2 & Hcur & Hdom & Hfor).
  injection Heq1 as Hcs <- <-.
  assert (Hb' : b = vs') by congruence. subst b.
  assert (Hcur_eq : U.current_slot r = U.rename_function_slot r slot)
    by (unfold U.current_slot; rewrite <- Hcs; reflexivity).
  rewrite Hcur_eq in Hcur.
  (* The closure at another slot, in the representation [rg]. *)
  assert (Hother :
            ∀ (g : function_slot) (rg : U.closure_repr),
              is_bound g fdecls = true ->
              U.cr_current rg = g -> U.cr_fields rg = U.cr_fields r ->
              U.cr_function_slots rg = U.cr_function_slots r ->
              changed_closure_rebuilt rg
                (Value_closure_of_set g fdecls vs_mid)
                (Value_closure_of_set (U.rename_function_slot r g)
                   (U.rename_function_decls r fdecls) vs')
              ∧ U.current_slot rg = U.rename_function_slot r g
              ∧ U.rename_function_decls rg fdecls
                = U.rename_function_decls r fdecls
              ∧ U.rename_function_slot rg = U.rename_function_slot r).
  { intros g rg Hg Hcurg Hfl Hfs.
    assert (Hren : U.rename_function_slot rg = U.rename_function_slot r).
    { unfold U.rename_function_slot. rewrite Hfs. reflexivity. }
    assert (Hrend : U.rename_function_decls rg fdecls
                    = U.rename_function_decls r fdecls).
    { rewrite !rename_decls_map, Hren. reflexivity. }
    assert (Hcg : U.current_slot rg = U.rename_function_slot r g).
    { unfold U.current_slot. rewrite Hcurg, Hren. reflexivity. }
    split; [ | split; [ exact Hcg | split; [ exact Hrend | exact Hren ] ] ].
    exists fdecls, vs_mid, vs'.
    split; [ rewrite Hcurg; reflexivity | ].
    split; [ rewrite Hcg, Hrend; reflexivity | ].
    split; [ rewrite Hcg, Hrend, Hcurg;
             exact (Hlren g (fst_of_bound g fdecls Hg)) | ].
    rewrite Hfl. split; [ exact Hdom | exact Hfor ]. }
  exists vs'. split; [ exact Hcr | ].
  rewrite <- Hcs in Hcur.
  destruct Hform as [[-> ->] | (csyms & s & -> & -> & Hfst & Hs & Hall)].
  - (* A closure made by a [Let]. *)
    rewrite Hcur_eq. split.
    { cbn [closure_in_set]. rewrite Hcur, Hl. reflexivity. }
    intros g c' Hg Hpc'.
    destruct (proj1 (is_bound_lookup g fdecls) Hg) as [idg Hlg].
    cbn [project_function_slot] in Hpc'.
    rewrite Pos.eqb_refl, Hcur, Hl in Hpc'.
    rewrite (Hlren g (fst_of_bound g fdecls Hg)), Hlg in Hpc'.
    cbv beta iota zeta in Hpc'. injection Hpc' as <-.
    exists (Value_closure_of_set g fdecls vs).
    split; [ cbn [project_function_slot]; rewrite Pos.eqb_refl, Hl, Hlg;
             reflexivity | ].
    split; [ reflexivity | ].
    intros rg Hcurg Hfl Hfs.
    destruct (Hother g rg Hg Hcurg Hfl Hfs) as (Hcrg & _ & _ & _).
    left. split; [ reflexivity | exact Hcrg ].
  - (* A symbol of a static set. *)
    destruct (Hall slot s Hs) as [Hls Hls'].
    assert (Hinj_s :
              ∀ g1 g2 : function_slot,
                g1 ∈ map fst csyms -> g2 ∈ map fst csyms ->
                U.rename_function_slot r g1 = U.rename_function_slot r g2 ->
                g1 = g2).
    { rewrite Hfst. exact Hinj. }
    split.
    { cbn [closure_in_set]. rewrite Hls'. cbv beta iota zeta.
      rewrite Hcur, Hl. reflexivity. }
    intros g c' Hg Hpc'.
    destruct (proj1 (is_bound_lookup g fdecls) Hg) as [idg Hlg].
    assert (Hgc : g ∈ map fst csyms)
      by (rewrite Hfst; exact (fst_of_bound g fdecls Hg)).
    destruct (proj1 (is_bound_lookup g csyms) (bound_in_fst g csyms Hgc))
      as [s_g Hsg].
    cbn [project_function_slot] in Hpc'.
    rewrite Hls' in Hpc'. cbv beta iota zeta in Hpc'.
    rewrite Pos.eqb_refl, Hcur, Hl in Hpc'.
    rewrite (Hlren g (fst_of_bound g fdecls Hg)), Hlg in Hpc'.
    rewrite (lookup_rename_symbols r csyms g Hinj_s Hgc), Hsg in Hpc'.
    cbv beta iota zeta in Hpc'. injection Hpc' as <-.
    exists (Value_symbol s_g).
    split; [ cbn [project_function_slot]; rewrite Hls; cbv beta iota zeta;
             rewrite Pos.eqb_refl, Hl, Hlg, Hsg; reflexivity | ].
    split; [ reflexivity | ].
    intros rg Hcurg Hfl Hfs.
    destruct (Hother g rg Hg Hcurg Hfl Hfs) as (Hcrg & Hcg & Hrend & Hren).
    assert (Hrs : rename_closure_symbols rg csyms
                  = rename_closure_symbols r csyms).
    { unfold rename_closure_symbols. rewrite Hren. reflexivity. }
    right. exists csyms, s_g, vs'.
    rewrite Hcg, Hrend, Hrs, Hren.
    split; [ reflexivity | split; [ reflexivity | ] ].
    split; [ exact Hsg | split; [ exact Hfst | split; [ exact Hcrg | ] ] ].
    exact Hall.
Qed.

(* The rule of a closure whose set changes, applied. *)
Lemma changed_sound (rw : rewrite_metadata -> flambda_type -> flambda_type)
    (m : rewrite_metadata) (t : flambda_type) (v v' : value)
    (repr : U.closure_repr) (set : set_of_closures) (slot : function_slot)
    (am : Alloc_mode.t) (entry : closures_entry) :
  rw_sound_u rw ->
  (∀ (m0 : rewrite_metadata) (k : flambda_kind) (w : value),
     kind_of_value w = k ->
     type_satisfied statics' valuation' w (rw m0 (unknown k))) ->
  type_in_fragment_with loose valuation t -> rel_u m v v' ->
  type_satisfied statics valuation v t ->
  changed_rule fx ctxu tenv reprs m t = Some (repr, set, slot, am, entry) ->
  type_satisfied statics' valuation' v'
    (rewrite_changed fx ctxu tenv cm rw repr set slot am entry t).
Proof.
  intros Hrw Hrwu Ht Hv Hsat Hch.
  unfold changed_rule in Hch.
  destruct (forgets m) eqn:Hm; [ discriminate Hch | ].
  destruct (kind t) eqn:Hkt; try discriminate Hch.
  destruct (Provers.meet_single_closures_entry tenv t)
    as [[[[[slot0 am0] [fts cts vsts]] ft] | | ] | ] eqn:Hmeet;
    try discriminate Hch.
  cbv zeta in Hch.
  match type of Hch with
  | context [refine_sets_of_closures fx ctxu m slot0 ?cids ?mb] =>
    set (mb0 := mb) in Hch;
    destruct (refine_sets_of_closures fx ctxu m slot0 cids mb0)
      as [ls mbl] eqn:Hr
  end.
  destruct ls as [ | set0 [ | ? ?]]; destruct mbl; try discriminate Hch.
  destruct (Keyed.lookup node_eqb (closure_at set0 slot0) reprs)
    as [repr0 | ] eqn:Hrepr; [ | discriminate Hch ].
  injection Hch as <- <- <- <- <-.
  destruct (meet_closures_head tenv t slot0 am0 _ ft Hmeet)
    as (e & known & isn & He & Hd & Hsingle).
  destruct (closure_of_type tenv statics valuation Henv t e known am0 isn slot0
              _ v He Hd Hsingle Hsat)
    as [-> | (fdecls & vs & case & Hcis & Hl & Hent & Hcase)].
  { (* [Null] *)
    rewrite (rel_u_const m Null v' Hv).
    assert (Hmn : expanded_maybe_null tenv t = true).
    { unfold expanded_maybe_null. rewrite He, Hd.
      pose proof (expand_head_sound statics valuation tenv t e _ Henv Hsat He)
        as Hse.
      unfold Expanded_type.to_type in Hse. rewrite Hd in Hse.
      rewrite type_satisfied_value in Hse. cbn [descr_satisfied] in Hse.
      rewrite head_of_kind_value_satisfied_eq in Hse.
      destruct Hse as [[_ His] | [Hnn _]]; [ | contradiction ].
      destruct isn; [ contradiction | reflexivity ]. }
    unfold rewrite_changed. cbv zeta. rewrite Hfix_null, Hmn. cbn [andb].
    unfold exactly_this_closure, create_closures, non_null_value.
    rewrite type_satisfied_value. cbn [descr_satisfied].
    rewrite head_of_kind_value_satisfied_eq. left.
    split; [ reflexivity | exact I ]. }
  pose proof (expand_head_fragment valuation tenv Hfrag t e He Ht) as Hfr_e.
  unfold Expanded_type.to_type in Hfr_e. rewrite Hd in Hfr_e.
  destruct (closures_case_fragment valuation known am0 isn slot0 case fts cts
              vsts Hfr_e (lookup_in slot0 case known Hl) Hent)
    as (Hcl & Hvl & Hcta & Hvsf).
  destruct Hcase as (Hidx & Hentry & _).
  rewrite Hent in Hentry.
  apply closures_entry_lookup_iff in Hentry as (Hfts & Hcts_sat & Hvsts_sat).
  destruct (index_slots fdecls vs (case_index case) Hidx)
    as [Hidx_f Hidx_v].
  pose proof (closure_in_set_slot statics v slot0 fdecls vs Hcis) as Hslot_b.
  destruct (proj1 (is_bound_lookup slot0 fdecls) Hslot_b) as [id Hlslot].
  (* The set kept is the set of the closure. *)
  assert (Hkept :
            ∀ sites : function_slot -> node,
              set_sites G fdecls sites -> describes sol m (sites slot0) ->
              (∀ (g : function_slot) (c : node) (code : Or_unknown.t code_id),
                 (g, (c, code)) ∈ set0 ->
                 is_bound g fdecls = true ∧ c = sites g)
              ∧ (∀ g : function_slot,
                   is_bound g fdecls = true -> is_bound g set0 = true)).
  { intros sites Hsites Hdesc.
    destruct (Hsets fdecls sites slot0 id Hlslot Hsites)
      as (S0 & HS0 & HS0in & HS0b).
    assert (Hself : g_constructor G (sites slot0) (Field_function_slot slot0)
                      (sites slot0)).
    { apply (proj2 (Hsites slot0 id Hlslot slot0 (sites slot0))).
      split; [ exact Hslot_b | reflexivity ]. }
    assert (Hat_slot : closure_at S0 slot0 = sites slot0).
    { unfold closure_at.
      destruct (proj1 (is_bound_lookup slot0 S0) (HS0b slot0 Hslot_b))
        as [[c code] HlS0].
      rewrite HlS0.
      exact (proj2 (HS0in slot0 c code (lookup_in slot0 (c, code) S0 HlS0))).
    }
    assert (Hcodes :
              ∀ p : function_slot * Or_unknown.t code_id,
                p ∈ map (fun g => (g, entry_code_id
                                        (Closures_entry fts cts vsts) g))
                      (domain cts) ->
                is_bound (fst p) S0 = true).
    { intros p Hp. apply in_map_iff in Hp as (g & <- & Hg). cbn [fst].
      apply HS0b. rewrite <- among_domain. apply Hidx_f.
      apply (proj1 (all_among _ _) Hcl). apply among_In. exact Hg. }
    pose proof (refine_keeps fx Hfix_refine is_local F T sets Hleast m slot0
                  _ mb0 S0 (sites slot0) Hm Hdesc Hself HS0 Hat_slot
                  (HS0b slot0 Hslot_b) Hcodes) as Hk.
    assert (Hk' : S0 ∈ fst (refine_sets_of_closures fx ctxu m slot0
                              (map (fun g => (g, entry_code_id
                                                   (Closures_entry fts cts
                                                      vsts) g))
                                 (domain cts))
                              mb0)) by exact Hk.
    rewrite Hr in Hk'. destruct Hk' as [<- | []].
    split; [ exact HS0in | exact HS0b ]. }
  assert (Hat :
            ∀ sites : function_slot -> node,
              set_sites G fdecls sites -> describes sol m (sites slot0) ->
              closure_at set0 slot0 = sites slot0).
  { intros sites Hsites Hdesc.
    destruct (Hkept sites Hsites Hdesc) as [Hin Hb].
    unfold closure_at.
    destruct (proj1 (is_bound_lookup slot0 set0) (Hb slot0 Hslot_b))
      as [[c code] HlS0].
    rewrite HlS0.
    exact (proj2 (Hin slot0 c code (lookup_in slot0 (c, code) set0 HlS0))).
  }
  destruct Hv as [Hun | Hchg].
  { (* A closure that does not change: its set is not kept so. *)
    exfalso.
    destruct (closure_rebuilt_view_u m v v' slot0 fdecls vs Hm Hun Hcis)
      as (sites & vs' & _ & Hdesc & Hsites & _ & Hnone & _).
    rewrite (Hat sites Hsites Hdesc), Hnone in Hrepr. discriminate Hrepr. }
  destruct Hchg as (slot1 & fdecls1 & vs1 & vs_mid & sites & r & Hb1
                    & Hsites1 & Hslots & Hdesc1 & Hlr & Hpair).
  rewrite (changed_pair_in_set r slot1 fdecls1 vs1 vs_mid v v' Hpair Hb1)
    in Hcis.
  injection Hcis as -> -> ->.
  rewrite (Hat sites Hsites1 Hdesc1), Hlr in Hrepr.
  injection Hrepr as <-.
  destruct (Hkept sites Hsites1 Hdesc1) as [HS0in HS0b].
  destruct Hreprs as [Hfsp Hrp].
  pose proof (Hrp (sites slot0) r Hlr) as Hnd_fs.
  (* The closures of the set at the other slots. *)
  assert (Hrg :
            ∀ g : function_slot,
              is_bound g fdecls = true ->
              is_bound g (U.cr_function_slots r) = true
              ∧ ∃ rg : U.closure_repr,
                  Keyed.lookup node_eqb (sites g) reprs = Some rg
                  ∧ U.cr_fields rg = U.cr_fields r
                  ∧ U.cr_function_slots rg = U.cr_function_slots r
                  ∧ U.cr_current rg = g).
  { intros g Hg.
    pose proof (Hfsp (sites slot0) (sites g) g
                  (proj2 (Hsites1 slot0 id Hlslot g (sites g))
                     (conj Hg eq_refl))) as H.
    rewrite Hlr in H.
    destruct (Keyed.lookup node_eqb (sites g) reprs) as [rg | ];
      [ | contradiction ].
    destruct H as (H1 & H2 & H3 & H4).
    split; [ exact H4 | exists rg; auto ]. }
  assert (Hinj :
            ∀ g1 g2 : function_slot,
              g1 ∈ map fst fdecls -> g2 ∈ map fst fdecls ->
              U.rename_function_slot r g1 = U.rename_function_slot r g2 ->
              g1 = g2).
  { intros g1 g2 H1 H2.
    apply (rename_inj r g1 g2 Hnd_fs);
      [ exact (proj1 (Hrg g1 (bound_in_fst g1 fdecls H1)))
      | exact (proj1 (Hrg g2 (bound_in_fst g2 fdecls H2))) ]. }
  assert (Hlren :
            ∀ g : function_slot,
              g ∈ map fst fdecls ->
              lookup (U.rename_function_slot r g)
                (U.rename_function_decls r fdecls)
              = lookup g fdecls).
  { intros g Hg. rewrite rename_decls_map.
    pose proof (lookup_rename (U.rename_function_slot r) snd fdecls g Hinj Hg)
      as E.
    etransitivity; [ exact E | ]. destruct (lookup g fdecls); reflexivity. }
  (* The closure of the third run, in the new representation. *)
  destruct (changed_pair_view r slot0 fdecls vs vs_mid v v' Hpair Hslot_b
              Hinj)
    as (vs' & Hcr & Hcis' & Hproj').
  destruct Hcr as (decls & vsA & vsB & Heq1 & Heq2 & _ & Hdom & Hfor).
  injection Heq1 as _ <- <-.
  assert (HvsB : vsB = vs') by congruence. subst vsB.
  assert (Hset_in :
            ∀ (g : function_slot) (c : node) (code : Or_unknown.t code_id),
              (g, (c, code)) ∈ set0 -> g ∈ map fst fdecls).
  { intros g c code Hin. apply fst_of_bound.
    exact (proj1 (HS0in g c code Hin)). }
  assert (Hinj0 :
            ∀ g1 g2 : function_slot,
              g1 ∈ map fst set0 -> g2 ∈ map fst set0 ->
              U.rename_function_slot r g1 = U.rename_function_slot r g2 ->
              g1 = g2).
  { intros g1 g2 H1 H2. apply Hinj.
    - apply in_map_iff in H1 as ([g' [c code]] & <- & H1).
      exact (Hset_in _ _ _ H1).
    - apply in_map_iff in H2 as ([g' [c code]] & <- & H2).
      exact (Hset_in _ _ _ H2). }
  (* The new value slots. *)
  set (cl := map (fun p : function_slot * (node * Or_unknown.t code_id) =>
                    fst (snd p))
               set0).
  assert (Hclm : ∀ b : node,
            b ∈ cl
            <-> ∃ g : function_slot, is_bound g fdecls = true ∧ b = sites g).
  { intros b. unfold cl. rewrite in_map_iff. split.
    - intros ([g [c code]] & <- & Hin). cbn [fst snd].
      destruct (HS0in g c code Hin) as [Hg ->]. exists g. auto.
    - intros (g & Hg & ->).
      destruct (proj1 (is_bound_lookup g set0) (HS0b g Hg))
        as [[c code] Hlg].
      exists (g, (c, code)). cbn [fst snd].
      split; [ exact (proj2 (HS0in g c code (lookup_in _ _ _ Hlg)))
             | exact (lookup_in _ _ _ Hlg) ]. }
  assert (Hvb : ∀ (w : value_slot) (ty : flambda_type),
            lookup w vsts = Some ty -> is_bound w vs = true).
  { intros w ty Hw. rewrite <- among_domain. apply Hidx_v.
    apply (proj1 (all_among _ _) Hvl). rewrite among_domain.
    apply is_bound_lookup. exists ty. exact Hw. }
  pose proof (Hleaves fdecls sites slot0 id r cl Hlslot Hsites1 Hlr Hclm)
    as Hrl.
  destruct (changed_slots_sound rw Hrw Hrwu t e known am0 isn slot0 id fts
              cts vsts fdecls vs vs_mid sites cl He Hd Hsingle Hvsf Hvb
              Hvsts_sat Hlslot Hslots Hclm r vs' Hrl Hdom Hfor)
    as [Hsn Hvs].
  unfold rewrite_changed. cbv zeta. rewrite He.
  rewrite (Hat sites Hsites1 Hdesc1).
  match goal with
  | |- context [exactly_this_closure ?s ?a ?b ?c ?d] =>
    assert (Hty' : type_satisfied statics' valuation' v'
                     (exactly_this_closure s a b c d))
  end.
  { apply exactly_this_closure_satisfied.
    exists (U.rename_function_decls r fdecls), vs'.
    split; [ exact Hcis' | ].
    split; [ | split ].
    - apply same_names_of_in. intros x. rewrite rename_decls_map, !map_map.
      cbn [fst]. split; intros Hx; apply in_map_iff in Hx as (p & <- & Hp);
        apply in_map_iff.
      + destruct p as [g [c code]].
        destruct (proj1 (is_bound_lookup g fdecls)
                    (proj1 (HS0in g c code Hp))) as [idg Hlg].
        exists (g, idg). split; [ reflexivity | exact (lookup_in _ _ _ Hlg) ].
      + destruct p as [g idg].
        assert (Hg : is_bound g fdecls = true).
        { apply bound_in_fst. apply in_map_iff. exists (g, idg). auto. }
        destruct (proj1 (is_bound_lookup g set0) (HS0b g Hg))
          as [[c code] Hlg].
        exists (g, (c, code)).
        split; [ reflexivity | exact (lookup_in _ _ _ Hlg) ].
    - exact Hsn.
    - apply closures_entry_lookup_iff. split; [ | split ].
      + intros g' ft' code Hg' Hcode.
        destruct (lookup_nth _ _ _ Hg') as [i Hi].
        rewrite nth_error_map in Hi.
        destruct (nth_error set0 i) as [[g [c oc]] | ] eqn:Hni;
          [ | discriminate Hi ].
        cbn in Hi. injection Hi as Hgg' Hft.
        assert (Hgin : g ∈ map fst set0).
        { apply in_map_iff. exists (g, (c, oc)).
          split; [ reflexivity | exact (nth_error_In _ _ Hni) ]. }
        subst g'.
        pose proof (lookup_rename (U.rename_function_slot r)
                   (fun p : function_slot * (node * Or_unknown.t code_id) =>
                      if closure_called ctxu (fst (snd p))
                      then
                        match entry_code_id (Closures_entry fts cts vsts)
                                (fst p)
                        with
                        | Or_unknown.Known code0 =>
                          Or_unknown.Known (Function_type code0)
                        | Or_unknown.Unknown => Or_unknown.Unknown
                        end
                      else Or_unknown.Unknown)
                   set0 g Hinj0 Hgin) as E.
        pose proof (eq_trans (eq_sym E) Hg') as Hg''. clear E Hg'.
        rename Hg'' into Hg'.
        rewrite (Hlren g (Hset_in g c oc (nth_error_In _ _ Hni))) in Hcode.
        destruct (lookup g set0) as [[c' oc'] | ]; cbn in Hg';
          [ | discriminate Hg' ].
        destruct (closure_called ctxu c'); [ | discriminate Hg' ].
        unfold entry_code_id in Hg'.
        cbn [closures_entry_find_function_type] in Hg'.
        destruct (lookup g fts) as [[ft1 | ] | ] eqn:Hlf; try discriminate Hg'.
        injection Hg' as <-. cbn [function_type_code_id].
        exact (Hfts g ft1 code Hlf Hcode).
      + intros g' ty closure Hg' Hproj.
        destruct (lookup_nth _ _ _ Hg') as [i Hi].
        rewrite nth_error_map in Hi.
        destruct (nth_error set0 i) as [[g [c oc]] | ] eqn:Hni;
          [ | discriminate Hi ].
        cbn in Hi. injection Hi as Hgg' _.
        assert (Hgin : g ∈ map fst set0).
        { apply in_map_iff. exists (g, (c, oc)).
          split; [ reflexivity | exact (nth_error_In _ _ Hni) ]. }
        subst g'.
        pose proof (Hset_in g c oc (nth_error_In _ _ Hni)) as Hgf.
        pose proof (bound_in_fst g fdecls Hgf) as Hgb.
        pose proof (lookup_rename (U.rename_function_slot r)
                   (fun p : function_slot * (node * Or_unknown.t code_id) =>
                      rw (Single_source (fst (snd p)))
                        (destructure_closure
                           (fun c0 => row_like_for_closures_get_closure c0
                                        (fst p))
                           (Some e)))
                   set0 g Hinj0 Hgin) as E.
        pose proof (eq_trans (eq_sym E) Hg') as Hg''. clear E Hg'.
        rename Hg'' into Hg'.
        destruct (lookup g set0) as [[c' oc'] | ] eqn:Hlg;
          cbn [option_map] in Hg'; [ | discriminate Hg' ].
        injection Hg' as <-.
        pose proof (proj2 (HS0in g c' oc' (lookup_in _ _ _ Hlg))) as ->.
        cbn [fst snd].
        match goal with
        | |- type_satisfied _ _ _ (rw _ ?X) =>
          assert (Edc : X = match lookup g cts with
                            | Some ty => ty
                            | None => unknown Value
                            end)
        end.
        { rewrite <- (destructure_closure_type e known am0 isn slot0 fts cts
                        vsts g Hd Hsingle).
          reflexivity. }
        rewrite Edc.
        (* The closure of the third run at the new slot. *)
        destruct (Hproj' g closure Hgb Hproj) as (cv & Hpc & Hkc & Hpair_g).
        destruct (lookup g cts) as [tyg | ] eqn:Htyg;
          [ | exact (Hrwu _ Value closure Hkc) ].
        pose proof (Hcts_sat g tyg cv Htyg Hpc) as Hsc.
        destruct (Hcta g tyg (lookup_in g tyg cts Htyg)) as [_ Hfrg].
        apply (Hrw (Single_source (sites g)) tyg cv closure Hfrg);
          [ | exact Hsc ].
        destruct (Hrg g Hgb) as (_ & rg & Hlrg' & Hfl & Hfs & Hcurg).
        right. exists g, fdecls, vs, vs_mid, sites, rg.
        split; [ exact Hgb | split; [ exact Hsites1 | ] ].
        split; [ exact Hslots | split; [ reflexivity | ] ].
        split; [ exact Hlrg' | exact (Hpair_g rg Hcurg Hfl Hfs) ].
      + exact Hvs. }
  destruct (fix_null fx && expanded_maybe_null tenv t); [ | exact Hty' ].
  unfold exactly_this_closure, create_closures, non_null_value in Hty' |- *.
  apply maybe_null_of_not_null. exact Hty'.
Qed.

(* The rule of a closure that keeps no set that changes does not apply
   to a closure whose set changes. *)
Lemma changed_not_closure_rule (m : rewrite_metadata) (t : flambda_type)
    (v v' : value) (spec : closure_rewrite) :
  changed_ext m v v' -> type_in_fragment_with loose valuation t ->
  type_satisfied statics valuation v t ->
  rewrite_rule fx ctxu tenv m t = Rule_closure spec -> False.
Proof.
  intros Hchg Ht Hsat Hrule.
  destruct (rewrite_rule_u m t spec Hrule) as [Hrule_p Hunch].
  unfold rewrite_rule in Hrule_p.
  destruct (forgets m) eqn:Hm; [ discriminate Hrule_p | ].
  destruct (kind t); try discriminate Hrule_p.
  destruct (Provers.meet_single_closures_entry tenv t)
    as [[[[[slot0 am0] [fts cts vsts]] ft] | | ] | ] eqn:Hmeet;
    try discriminate Hrule_p.
  destruct (meet_closures_head tenv t slot0 am0 _ ft Hmeet)
    as (e & known & isn & He & Hd & Hsingle).
  destruct Hchg as (slot1 & fdecls & vs & vs_mid & sites & r & Hb1
                    & Hsites & _ & Hdesc & Hlr & Hpair).
  destruct (closure_of_type tenv statics valuation Henv t e known am0 isn slot0
              _ _ He Hd Hsingle Hsat)
    as [Habs | (fdecls' & vs' & case & Hcis & Hl & Hent & Hcase)].
  { destruct Hpair as [[Hv0 _] | (csyms & s & vs'' & Hv0 & _)];
      rewrite Hv0 in Habs; discriminate Habs. }
  rewrite (changed_pair_in_set r slot1 fdecls vs vs_mid v v' Hpair Hb1)
    in Hcis.
  injection Hcis as -> <- <-.
  destruct (proj1 (is_bound_lookup slot0 fdecls) Hb1) as [id Hlslot].
  pose proof (expand_head_fragment valuation tenv Hfrag t e He Ht) as Hfr_e.
  unfold Expanded_type.to_type in Hfr_e. rewrite Hd in Hfr_e.
  destruct (closures_case_fragment valuation known am0 isn slot0 case fts cts
              vsts Hfr_e (lookup_in slot0 case known Hl) Hent)
    as (Hcl & _ & _ & _).
  destruct Hcase as (Hidx & _).
  destruct (index_slots fdecls vs (case_index case) Hidx) as [Hidx_f _].
  assert (Hslot_b : is_bound slot0 fdecls = true)
    by (unfold is_bound; rewrite Hlslot; reflexivity).
  destruct (Hsets fdecls sites slot0 id Hlslot Hsites)
    as (S0 & HS0 & HS0in & HS0b).
  assert (Hself : g_constructor G (sites slot0) (Field_function_slot slot0)
                    (sites slot0)).
  { apply (proj2 (Hsites slot0 id Hlslot slot0 (sites slot0))).
    split; [ exact Hslot_b | reflexivity ]. }
  destruct (proj1 (is_bound_lookup slot0 S0) (HS0b slot0 Hslot_b))
    as [[c code] HlS0].
  pose proof (lookup_in slot0 (c, code) S0 HlS0) as HinS0.
  assert (Hc0 : c = sites slot0) by exact (proj2 (HS0in _ _ _ HinS0)).
  assert (Hat_slot : closure_at S0 slot0 = sites slot0).
  { unfold closure_at. rewrite HlS0. exact Hc0. }
  assert (Hcodes :
            ∀ p : function_slot * Or_unknown.t code_id,
              p ∈ map (fun g => (g, entry_code_id
                                      (Closures_entry fts cts vsts) g))
                    (domain cts) ->
              is_bound (fst p) S0 = true).
  { intros p Hp. apply in_map_iff in Hp as (g & <- & Hg). cbn [fst].
    apply HS0b. rewrite <- among_domain. apply Hidx_f.
    apply (proj1 (all_among _ _) Hcl). apply among_In. exact Hg. }
  pose proof (refine_keeps fx Hfix_refine is_local F T sets Hleast m slot0
                _ Must_be_local S0 (sites slot0) Hm Hdesc Hself HS0 Hat_slot
                (HS0b slot0 Hslot_b) Hcodes) as Hk.
  pose proof (Hunch slot0 am0 fts cts vsts ft Must_be_local S0 slot0 c code
                eq_refl Hk HinS0) as Hnone.
  rewrite Hc0, Hlr in Hnone. discriminate Hnone.
Qed.

(* The rewriting with changes, by induction on its fuel. *)
Lemma rewrite_sound_u (fuel : nat) :
  rw_sound_u (rewrite_arbitrary_u fx ctxu tenv canon cm reprs fuel)
  ∧ rw_sound_u (rewrite_u fx ctxu tenv canon cm reprs fuel).
Proof.
  induction fuel as [ | fuel [IHa IHr]]; split; intros m t v v' Ht Hv Hsat.
  - exact (sat_unknown_of_kind _ _ _ _ v v' t Hsat (rel_u_kind m v v' Hv)).
  - exact (sat_unknown_of_kind _ _ _ _ v v' t Hsat (rel_u_kind m v v' Hv)).
  - cbn [rewrite_arbitrary_u].
    destruct (get_alias_opt t) as [s | ] eqn:Ha;
      [ | exact (IHr m t v v' Ht Hv Hsat) ].
    pose proof (proj1 (get_alias_satisfied _ _ v t s Ha) Hsat) as [Hs Hkt].
    pose proof (proj2 Ht s (kind t) v (get_alias_in_aliases t s Ha) Hs)
      as Hunalloc.
    destruct (Typing_env.get_canonical_simple_exn tenv
                (Some Name_mode.in_types) None s)
      as [[[x | sym | c] | ] | ] eqn:Hcan;
      try exact (sat_unknown_of_kind _ _ _ _ v v' t Hsat
                   (rel_u_kind m v v' Hv)).
    + destruct (fix_alias fx && forgets m);
        [ exact (sat_unknown_of_kind _ _ _ _ v v' t Hsat
                   (rel_u_kind m v v' Hv)) | ].
      rewrite (rel_u_unallocated m v v' Hunalloc Hv).
      apply alias_satisfied. split; [ | exact Hkt ].
      change (value_of_name valuation' (canon (Name_var x) (kind t) m)
              = Some v).
      rewrite (Hcopies s (Name_var x) (kind t) m Hcan). exact Hs.
    + destruct (fix_alias fx && forgets m);
        [ exact (sat_unknown_of_kind _ _ _ _ v v' t Hsat
                   (rel_u_kind m v v' Hv)) | ].
      rewrite (rel_u_unallocated m v v' Hunalloc Hv).
      apply alias_satisfied. split; [ | exact Hkt ].
      change (value_of_name valuation' (canon (Name_symbol sym) (kind t) m)
              = Some v).
      rewrite (Hcopies s (Name_symbol sym) (kind t) m Hcan). exact Hs.
    + pose proof (canonical_eval tenv statics valuation Henv s (Const c) Hcan)
        as Hceq.
      rewrite Hs in Hceq. cbn in Hceq. injection Hceq as <-.
      apply (IHr m (type_for_const c) (Value_const c) v').
      * apply type_for_const_fragment.
      * exact Hv.
      * apply type_for_const_satisfied.
  - cbn [rewrite_u].
    destruct (changed_rule fx ctxu tenv reprs m t)
      as [[[[[repr set] slot] am] entry] | ] eqn:Hch.
    { exact (changed_sound (rewrite_arbitrary_u fx ctxu tenv canon cm reprs
                              fuel)
               m t v v' repr set slot am entry IHa
               (fun m0 k w Hk => rewrite_u_unknown fuel m0 k w Hk)
               Ht Hv Hsat Hch). }
    destruct (rewrite_rule fx ctxu tenv m t) as [ | | spec] eqn:Hrule.
    + assert (Hm : forgets m = false).
      { unfold rewrite_rule in Hrule.
        destruct (forgets m); [ discriminate Hrule | reflexivity ]. }
      exact (identity_sound_u (rewrite_arbitrary_u fx ctxu tenv canon cm reprs
                                 fuel)
               IHa (fields_forget_u fuel) m t v v' Hm Ht Hv Hsat).
    + exact (sat_unknown_of_kind _ _ _ _ v v' t Hsat (rel_u_kind m v v' Hv)).
    + destruct Hv as [Hun | Hchg].
      * exact (closure_sound_u (rewrite_arbitrary_u fx ctxu tenv canon cm
                                  reprs fuel)
                 m t v v' spec IHa (rewrite_arbitrary_u_alias fuel IHa) Ht Hun
                 Hsat Hrule).
      * destruct (changed_not_closure_rule m t v v' spec Hchg Ht Hsat Hrule).
Qed.

End Changed_sound.

(* The static environments of the section [Changed_sound], for the two
   relations. [rebuilt_changed] relates no symbol whose allocation
   changes. *)
Lemma rebuilt_changed_symbol (G : graph) (sol : solution)
    (reprs : list (node * U.closure_repr)) (s : symbol) (n : node)
    (v' : value) :
  rebuilt_changed G sol reprs (Value_symbol s) n v' ->
  allocation_repr sol reprs (Node_symbol s) = None.
Proof.
  intros H. apply rebuilt_changed_unfold in H. cbn [rebuilt_changed_step] in H.
  exact (proj2 (proj2 (proj2 H))).
Qed.

Lemma statics_changed_none (G : graph) (sol : solution)
    (reprs : list (node * U.closure_repr)) (statics statics' : static_env) :
  ∀ (s : symbol) (n : node) (v' : value)
    (allocated : statically_allocated_value) (r : U.closure_repr),
    rebuilt_changed G sol reprs (Value_symbol s) n v' ->
    lookup s (static_values statics) = Some allocated ->
    allocation_repr sol reprs (Node_symbol s) = Some r ->
    static_set_changed_rebuilt G sol (rebuilt_changed G sol reprs) r s
      allocated statics statics'.
Proof.
  intros s n v' allocated r H _ Hr.
  rewrite (rebuilt_changed_symbol G sol reprs s n v' H) in Hr. discriminate Hr.
Qed.

Lemma statics_static_none (G : graph) (sol : solution)
    (reprs : list (node * U.closure_repr)) (statics statics' : static_env) :
  statics_rebuilt_static_changed G sol reprs statics statics' ->
  ∀ (s : symbol) (allocated : statically_allocated_value),
    lookup s (static_values statics) = Some allocated ->
    s_has_usage sol (Node_symbol s) = true ->
    allocation_repr sol reprs (Node_symbol s) = None ->
    static_rebuilt_with G sol (rebuilt_static_changed G sol reprs) s allocated
      (lookup s (static_values statics')).
Proof.
  intros H s allocated Hl Hhu Hnc. pose proof (H s allocated Hl Hhu) as H1.
  rewrite Hnc in H1. exact H1.
Qed.

Lemma statics_static_some (G : graph) (sol : solution)
    (reprs : list (node * U.closure_repr)) (statics statics' : static_env) :
  statics_rebuilt_static_changed G sol reprs statics statics' ->
  ∀ (s : symbol) (n : node) (v' : value)
    (allocated : statically_allocated_value) (r : U.closure_repr),
    rebuilt_static_changed G sol reprs (Value_symbol s) n v' ->
    lookup s (static_values statics) = Some allocated ->
    allocation_repr sol reprs (Node_symbol s) = Some r ->
    static_set_changed_rebuilt G sol (rebuilt_static_changed G sol reprs) r s
      allocated statics statics'.
Proof.
  intros H s n v' allocated r Hrc Hl Hr.
  apply rebuilt_static_changed_unfold in Hrc.
  cbn [rebuilt_static_changed_step] in Hrc.
  destruct Hrc as (_ & _ & Hhu).
  pose proof (H s allocated Hl Hhu) as H1. rewrite Hr in H1. exact H1.
Qed.

(* The closure types for every value, wherever the closures that change
   are held: the induction of [Changed_sound], from a value at a node
   ([rel_of_rc]), for [rebuilt_changed]. *)
Theorem schedule_stored_type_sound : schedule_stored_type_sound_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Henv
    Hfrag Halloc Hst Hwhole Hcopies Hreprs Hnoslots Ht Hrv Hat Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (least_closed_tables is_local F T Hle) as Hc.
  exact (proj1 (rewrite_sound_u all_fixes eq_refl (or_introl eq_refl) eq_refl
                  eq_refl is_local F T sets tenv canon statics statics'
                  valuation valuation' true _ _ _
                  (rebuilt_changed_static_closed _ _ _) Hc Hle Hlocal
                  Hsets Henv Hfrag Halloc Hst
                  (statics_changed_none _ _ _ _ _) Hcopies
                  (fun _ => Hwhole) Hreprs
                  (reprs_leaves_ok_of_no_slots is_local F T _ _ Hnoslots) fuel)
           m t v v' Ht
           (rel_of_rc is_local F T statics statics' _ _
              (rebuilt_changed_static_closed _ _ _) Hc
              (statics_changed_none _ _ _ _ _) m n v v' Hrv Hat)
           Hsat).
Qed.

Theorem schedule_stored_type_sound_landed :
  schedule_stored_type_sound_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Henv
    Hfrag Halloc Hst Hwhole Hcopies Hreprs Hnoslots Ht Hrv Hat Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (least_closed_tables is_local F T Hle) as Hc.
  exact (proj1 (rewrite_sound_u landed_fixes eq_refl (or_intror eq_refl) eq_refl
                  eq_refl is_local F T sets tenv canon statics statics'
                  valuation valuation' true _ _ _
                  (rebuilt_changed_static_closed _ _ _) Hc Hle Hlocal
                  Hsets Henv Hfrag Halloc Hst
                  (statics_changed_none _ _ _ _ _) Hcopies
                  (fun _ => Hwhole) Hreprs
                  (reprs_leaves_ok_of_no_slots is_local F T _ _ Hnoslots) fuel)
           m t v v' Ht
           (rel_of_rc is_local F T statics statics' _ _
              (rebuilt_changed_static_closed _ _ _) Hc
              (statics_changed_none _ _ _ _ _) m n v v' Hrv Hat)
           Hsat).
Qed.
(* Where no closure that changes is held but at a function slot
   ([changed_unstored]), the runs of the statements with it are related
   as those without it ask: what a field or a value slot holds is related
   by [rebuilt_value] at a node where no allocation changes
   ([held_rebuilt]), which [rebuilt_changed] relates as well. *)
Section Unstored.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Variable reprs : list (node * U.closure_repr).

Local Abbreviation G := (graph_of_facts F).
Local Abbreviation sol := (solution_of_tables T).

Hypothesis Hc : closed is_local G sol.
Hypothesis Hunst : changed_unstored G sol reprs.

(* No allocation that may come to [n] changes. *)
Definition unchanged_at (n : node) : Prop :=
  ∀ a : node,
    may_come_from sol a n -> s_has_source sol a = true ->
    Keyed.lookup node_eqb a reprs = None.

Definition held_rebuilt (v : value) (n : node) (v' : value) : Prop :=
  rebuilt_value G sol v n v' ∧ s_has_usage sol n = true ∧ unchanged_at n.

Lemma unchanged_alloc (a n : node) :
  unchanged_at n -> may_come_from sol a n -> allocation_repr sol reprs a = None.
Proof.
  intros Hun Hm. unfold allocation_repr.
  destruct (s_has_source sol a) eqn:Hhs; [ exact (Hun a Hm Hhs) | reflexivity ].
Qed.

(* What is held in a field other than a function slot does not change. *)
Lemma held_unchanged (a from : node) (f : field) :
  g_constructor G a f from -> (∀ g : function_slot, f <> Field_function_slot g)
  -> unchanged_at from.
Proof.
  intros Hcons Hf c Hmc Hhc. exact (Hunst a f from c Hcons Hf Hmc Hhc).
Qed.

Lemma held_value_slots (fdecls : list (function_slot * code_id))
    (sites : function_slot -> node) (vs vs' : list (value_slot * value)) :
  for_all_bindings
    (value_slot_rebuilt G sol (rebuilt_value G sol) fdecls sites vs') vs ->
  for_all_bindings (value_slot_rebuilt G sol held_rebuilt fdecls sites vs')
    vs.
Proof.
  apply for_all_bindings_impl. intros w x H f id Hl Hfu.
  destruct (H f id Hl Hfu) as (from & x' & Hsh & Hhs & Hhu & Hlx & Hrv).
  exists from, x'.
  split; [ exact Hsh | split; [ exact Hhs | split; [ exact Hhu | ] ] ].
  split; [ exact Hlx | split; [ exact Hrv | split; [ exact Hhu | ] ] ].
  apply (held_unchanged (sites f) from (Field_value_slot w));
    [ exact (proj2 (Hsh f id Hl from) eq_refl) | intros g Hg; discriminate Hg ].
Qed.

Lemma held_fields (a : node) (fields fields' : list value) (k : nat) :
  fields_rebuilt (field_rebuilt G sol (rebuilt_value G sol) a) k fields
    fields' ->
  fields_rebuilt (field_rebuilt G sol held_rebuilt a) k fields fields'.
Proof.
  apply fields_rebuilt_impl.
  intros i x x' (from & Hcons & Hused & Hunused). exists from.
  split; [ exact Hcons | split; [ | exact Hunused ] ].
  intros Hfu. destruct (Hused Hfu) as [Hhu Hrv].
  split; [ exact Hhu | split; [ exact Hrv | split; [ exact Hhu | ] ] ].
  apply (held_unchanged a from _ Hcons). intros g Hg. discriminate Hg.
Qed.

Lemma held_closed : rebuilt_changed_closed G sol reprs held_rebuilt.
Proof.
  intros v n v' (Hrv & Hhu & Hun).
  destruct v as [c | code vs0 | slot fdecls vs | s | tag fields | elements
                | c | l | callee args arity];
    cbn [rebuilt_value] in Hrv; cbn [rebuilt_changed_step];
    try contradiction; try exact Hrv.
  - destruct Hrv as (sites & vs' & -> & Hmcf & Hsites & Hslots).
    exists sites, vs'.
    split; [ exact Hmcf | split; [ exact Hsites | split ] ].
    + exact (held_value_slots _ _ _ _ Hslots).
    + rewrite (unchanged_alloc _ n Hun Hmcf). reflexivity.
  - destruct Hrv as (-> & Hmcf & Hhus).
    split; [ reflexivity | split; [ exact Hmcf | split ] ].
    + exact (Hhus Hhu).
    + exact (unchanged_alloc _ n Hun Hmcf).
  - destruct Hrv as (a & fields' & Hmcf & Hhs & -> & Hfields).
    exists a, fields'.
    split; [ exact Hmcf | split; [ exact Hhs | split; [ reflexivity | ] ] ].
    exact (held_fields a _ _ _ Hfields).
Qed.

Lemma held_rc (v : value) (n : node) (v' : value) :
  held_rebuilt v n v' -> rebuilt_changed G sol reprs v n v'.
Proof. exact (rebuilt_changed_of_closed G sol reprs _ v n v' held_closed). Qed.

Lemma statics_changed_of_unstored (statics statics' : static_env) :
  statics_rebuilt G sol statics statics' ->
  statics_rebuilt_changed G sol reprs statics statics'.
Proof.
  intros Hst s allocated Hl Hhu _. pose proof (Hst s allocated Hl Hhu) as H.
  destruct allocated; cbn [static_rebuilt] in H; cbn [static_rebuilt_with];
    try exact H.
  - destruct H as (sites & vs' & H1 & H2 & H3 & H4). exists sites, vs'.
    split; [ exact H1 | split; [ exact H2 | split; [ exact H3 | ] ] ].
    refine (for_all_bindings_impl _ _ _ _ (held_value_slots _ _ _ _ H4)).
    intros w x Hw.
    exact (value_slot_rebuilt_impl G sol held_rebuilt _ _ _ _ w x held_rc Hw).
  - destruct H as (fields' & H1 & H2). exists fields'.
    split; [ exact H1 | ].
    refine (fields_rebuilt_impl _ _ _ _ _ _ (held_fields _ _ _ _ H2)).
    intros i x x' Hx. exact (field_rebuilt_impl G sol _ _ _ i x x' held_rc Hx).
Qed.

Lemma sets_whole_of_unstored (statics statics' : static_env) :
  static_sets_whole sol statics statics' ->
  static_sets_whole_unchanged sol reprs statics statics'.
Proof.
  intros H s slot csyms fdecls vs Hl Hhu _.
  exact (H s slot csyms fdecls vs Hl Hhu).
Qed.

(* The closure of the statements with [changed_unstored]: a closure whose
   set changes, whose value slots hold what does not change. *)
Lemma rebuilt_changed_of_runs (statics : static_env) (n : node)
    (v v_mid v' : value) :
  closure_in_set statics v <> None -> rebuilt_value G sol v n v_mid ->
  changed_at sol reprs n v_mid v' -> rebuilt_changed G sol reprs v n v'.
Proof.
  intros Hcis Hrv [(a & Ha & Hha) Hall].
  destruct (Hall a Ha Hha) as (r0 & _ & Hcr0).
  destruct v as [c | code vs0 | slot fdecls vs | s | tag fields | elements
                | c | l | callee args arity];
    cbn [rebuilt_value closure_in_set] in Hrv, Hcis; try contradiction.
  2:{ destruct Hrv as (-> & _).
      destruct Hcr0 as (d & a1 & b1 & Habs & _). discriminate Habs. }
  destruct (lookup slot fdecls) as [id | ] eqn:Hl; [ | contradiction ].
  destruct Hrv as (sites & vs_mid & -> & Hmcf & Hsites & Hslots).
  assert (Hb : is_bound slot fdecls = true)
    by (unfold is_bound; rewrite Hl; reflexivity).
  assert (Hhs : s_has_source sol (sites slot) = true).
  { apply (has_source_function_slot _ _ _ Hc _ _ (sites slot)
             (proj2 (Hsites slot id Hl slot (sites slot)) (conj Hb eq_refl))
             eq_refl). }
  destruct (Hall (sites slot) Hmcf Hhs) as (r & Hlr & Hcr).
  apply rebuilt_changed_fold. cbn [rebuilt_changed_step].
  exists sites, vs_mid.
  split; [ exact Hmcf | split; [ exact Hsites | split ] ].
  - refine (for_all_bindings_impl _ _ _ _ (held_value_slots _ _ _ _ Hslots)).
    intros w x Hw.
    exact (value_slot_rebuilt_impl G sol held_rebuilt _ _ _ _ w x held_rc Hw).
  - rewrite (allocation_repr_source sol reprs _ Hhs), Hlr. exact Hcr.
Qed.

End Unstored.

(* The statements with [changed_unstored], as corollaries. *)
Theorem schedule_changed_type_sound : schedule_changed_type_sound_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v_mid v' Hleast Hlocal Hsets
    Henv Hfrag Halloc Hst Hwhole Hcopies Hunst Hreprs Hnoslots Ht Hcis Hrv
    Hat Hch Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (least_closed_tables is_local F T Hle) as Hc.
  exact (schedule_stored_type_sound is_local F T sets dominated to_unbox tcr e
           tenv canon statics statics' valuation valuation' fuel m t n v v'
           Hleast Hlocal Hsets Henv Hfrag Halloc
           (statics_changed_of_unstored F T _ Hunst _ _ Hst)
           (sets_whole_of_unstored T _ _ _ Hwhole) Hcopies Hreprs Hnoslots Ht
           (rebuilt_changed_of_runs is_local F T _ Hc Hunst statics n v v_mid
              v' Hcis Hrv Hch)
           Hat Hsat).
Qed.

Theorem schedule_changed_type_sound_landed :
  schedule_changed_type_sound_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v_mid v' Hleast Hlocal Hsets
    Henv Hfrag Halloc Hst Hwhole Hcopies Hunst Hreprs Hnoslots Ht Hcis Hrv
    Hat Hch Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (least_closed_tables is_local F T Hle) as Hc.
  exact (schedule_stored_type_sound_landed is_local F T sets dominated to_unbox
           tcr e tenv canon statics statics' valuation valuation' fuel m t n v
           v' Hleast Hlocal Hsets Henv Hfrag Halloc
           (statics_changed_of_unstored F T _ Hunst _ _ Hst)
           (sets_whole_of_unstored T _ _ _ Hwhole) Hcopies Hreprs Hnoslots Ht
           (rebuilt_changed_of_runs is_local F T _ Hc Hunst statics n v v_mid
              v' Hcis Hrv Hch)
           Hat Hsat).
Qed.

(* ======================================================================== *)
(* The representations of the unit                                          *)
(* ======================================================================== *)

(* The changes of representation from the table [tcr]: each name has the
   representation of the set of a closure [x] of the table, whose fields
   are those that the analysis makes of the fields read from the closures
   of that set, at the function slot of a closure of it that dominates the
   name. *)
Lemma changed_representations_in (F : facts) (T : tables)
    (cm : finite_map variable) (dominated : list (node * node))
    (to_unbox : list node) (is_local : field -> bool) (tcr : list node)
    (next : positive) (c : node) (r : U.closure_repr) :
  (c, r)
    ∈ fst (U.changed_representations F T cm dominated to_unbox is_local tcr
             next) ->
  ∃ (x f0 : node) (fuel : nat) (next' : positive),
    (U.cr_current r, f0) ∈ U.set_function_slots F x
    ∧ (f0, c) ∈ dominated
    ∧ U.cr_fields r
      = fst (U.mk_unboxed_fields F T cm dominated to_unbox fuel x
               (U.get_fields_of_constructors F T is_local
                  (map snd (U.set_function_slots F x)))
               next').
Proof.
  rewrite UFP.changed_representations_depth.
  match goal with
  | |- context [List.fold_left ?h tcr _] =>
    set (step := h)
  end.
  assert (Hgen :
    ∀ (l : list node) (acc : list (node * U.closure_repr))
      (seen : list node) (n : positive),
      (∀ p : node * U.closure_repr,
         p ∈ acc ->
         ∃ (x f0 : node) (fuel : nat) (next' : positive),
           (U.cr_current (snd p), f0) ∈ U.set_function_slots F x
           ∧ (f0, fst p) ∈ dominated
           ∧ U.cr_fields (snd p)
             = fst (U.mk_unboxed_fields F T cm dominated to_unbox fuel x
                      (U.get_fields_of_constructors F T is_local
                         (map snd (U.set_function_slots F x)))
                      next')) ->
      ∀ p : node * U.closure_repr,
        p ∈ fst (fst (List.fold_left step l (acc, seen, n))) ->
        ∃ (x f0 : node) (fuel : nat) (next' : positive),
          (U.cr_current (snd p), f0) ∈ U.set_function_slots F x
          ∧ (f0, fst p) ∈ dominated
          ∧ U.cr_fields (snd p)
            = fst (U.mk_unboxed_fields F T cm dominated to_unbox fuel x
                     (U.get_fields_of_constructors F T is_local
                        (map snd (U.set_function_slots F x)))
                     next')).
  { induction l as [ | x l IH]; intros acc seen n Hacc; [ exact Hacc | ].
    cbn [List.fold_left].
    destruct (step (acc, seen, n) x) as [[acc' seen'] n'] eqn:Hstep.
    apply IH. intros p Hp.
    unfold step in Hstep. cbv beta iota in Hstep.
    destruct (mem_node x seen);
      [ injection Hstep as <- _ _; exact (Hacc p Hp) | ].
    destruct (U.set_function_slots F x) as [ | [fs0 f00] l0] eqn:Hl;
      [ injection Hstep as <- _ _; exact (Hacc p Hp) | ].
    destruct (U.mk_unboxed_fields F T cm dominated to_unbox
                (UF.unboxing_depth T) x
                (U.get_fields_of_constructors F T is_local
                   (map snd ((fs0, f00) :: l0)))
                n)
      as [fields n1] eqn:Hmk.
    destruct (U.rename_slots (map fst ((fs0, f00) :: l0)) n1) as [fss n2].
    injection Hstep as <- _ _.
    apply in_app_or in Hp as [Hp | Hp]; [ exact (Hacc p Hp) | ].
    assert (Hpf : ∃ (fs : function_slot) (f : node),
              (fs, f) ∈ (fs0, f00) :: l0
              ∧ p ∈ flat_map
                      (fun '(a, c) =>
                         if node_eqb a f
                         then [(c, U.Closure_repr fields fss fs)]
                         else [])
                      dominated).
    { apply in_app_or in Hp as [Hp1 | Hp1].
      - exists fs0, f00. split; [ left; reflexivity | exact Hp1 ].
      - apply in_flat_map in Hp1 as ([fs f] & Hfs & Hp2). exists fs, f.
        split; [ right; exact Hfs | exact Hp2 ]. }
    clear Hp. destruct Hpf as (fs & f & Hfs & Hp).
    apply in_flat_map in Hp as ([a c'] & Hd & Hp3).
    destruct (node_eqb a f) eqn:Haf; [ | destruct Hp3 ].
    destruct Hp3 as [<- | []]. apply node_eqb_eq in Haf. subst a.
    exists x, f, (UF.unboxing_depth T), n.
    cbn [fst snd U.cr_current U.cr_fields].
    rewrite Hl.
    split; [ exact Hfs | split; [ exact Hd | rewrite Hmk; reflexivity ] ]. }
  destruct (List.fold_left step tcr ([], [], next)) as [[acc seen] n] eqn:Hf.
  intros Hin. cbn [fst] in Hin.
  assert (Hin' : (c, r) ∈ fst (fst (List.fold_left step tcr ([], [], next))))
    by (rewrite Hf; exact Hin).
  exact (Hgen tcr [] [] next (fun p H => match H with end) (c, r) Hin').
Qed.

Lemma set_function_slots_in (F : facts) (x : node) (g : function_slot)
    (b : node) :
  (g, b) ∈ U.set_function_slots F x ->
  g_constructor (graph_of_facts F) x (Field_function_slot g) b.
Proof.
  unfold U.set_function_slots. intros H. apply in_compact in H.
  apply lookup_in in H.
  apply in_flat_map in H as ([[base f] y] & Hin & H).
  destruct f; try destruct H.
  destruct (node_eqb base x) eqn:E; [ | destruct H ].
  destruct H as [Heq | []]. injection Heq as <- <-.
  apply node_eqb_eq in E. subst. exact Hin.
Qed.

Lemma set_function_slots_has (F : facts) (x : node) (g : function_slot)
    (b : node) :
  g_constructor (graph_of_facts F) x (Field_function_slot g) b ->
  ∃ b' : node, (g, b') ∈ U.set_function_slots F x.
Proof.
  intros H. unfold U.set_function_slots.
  match goal with
  | |- ∃ _, _ ∈ compact ?l => set (L := l)
  end.
  assert (Hg : (g, b) ∈ L).
  { unfold L. apply in_flat_map. exists (x, Field_function_slot g, b).
    split; [ exact H | ]. cbn. rewrite node_eqb_refl. left. reflexivity. }
  assert (Hb : is_bound g L = true).
  { rewrite is_bound_among. apply among_In. apply in_map_iff.
    exists (g, b). auto. }
  apply is_bound_lookup in Hb as [b' Hb']. exists b'.
  apply in_compact. exact Hb'.
Qed.

(* The representations of the unit ask what the leaves need: the fields of
   the representation of a closure are read from the closures of its set,
   the set of a closure of [tcr] that dominates it. *)
Lemma unit_reprs_leaves_ok (is_local : field -> bool) (F : facts)
    (T : tables) (dominated : list (node * node)) (to_unbox tcr : list node)
    (e : expr) :
  least_either is_local F T ->
  block_fields_of_one_kind (graph_of_facts F) ->
  function_slots_mutual (graph_of_facts F) ->
  U.check_dominated T dominated = true ->
  UCS.check_unboxed_uses F T
    (fst (U.unit_unboxed_fields F T dominated to_unbox e))
  = true ->
  reprs_leaves_ok is_local F T (U.bound_code_my_closures e)
    (U.unit_changed_representations is_local F T dominated to_unbox tcr e).
Proof.
  intros Hleast Hkinds Hmut Hdomc Huses fdecls sites slot id r cl Hl Hsites
    Hlr Hcl.
  pose proof (least_closed_tables is_local F T Hleast) as Hc.
  apply (keyed_lookup_in node_eqb node_eqb_decides) in Hlr.
  unfold U.unit_changed_representations in Hlr.
  destruct (changed_representations_in F T _ dominated to_unbox is_local tcr
              _ _ r Hlr)
    as (x & f0 & fuel & next' & Hfs & Hd & Hfields).
  set (a := sites slot) in *.
  assert (Hself : g_constructor (graph_of_facts F) a (Field_function_slot slot)
                    a).
  { apply (proj2 (Hsites slot id Hl slot a)).
    split; [ unfold is_bound; rewrite Hl; reflexivity | reflexivity ]. }
  destruct (proj1 (FlambdaReaperUnboxingProofs.check_dominated_sound T
                     dominated Hdomc f0 a)
              (proj2 (mem_pair_In f0 a dominated) Hd))
    as (Hsrc & Hhs & Hnm).
  assert (Hna : s_any_source (solution_of_tables T) a = false).
  { apply not_true_iff_false. intros H. apply Hnm. left. exact H. }
  pose proof (sources_constructor _ _ _ Hc a (Field_function_slot slot) a
                Hself Hna) as Haa.
  pose proof (has_source_function_slot _ _ _ Hc a (Field_function_slot slot) a
                Hself eq_refl) as Hha.
  assert (Hf0 : f0 = a).
  { destruct (node_eqb f0 a) eqn:E; [ apply node_eqb_eq in E; exact E | ].
    exfalso. apply Hnm. right. exists f0, a.
    split; [ exact Hsrc | split; [ exact Hhs | split; [ exact Haa | ] ] ].
    split; [ exact Hha | ]. intros Heq. rewrite Heq, node_eqb_refl in E.
    discriminate E. }
  subst f0.
  pose proof (set_function_slots_in F x _ a Hfs) as Hxa.
  destruct (Hmut x a _ Hxa) as (g' & Hax).
  destruct (proj1 (Hsites slot id Hl g' x) Hax) as [Hg' Hx].
  destruct (proj1 (is_bound_lookup g' fdecls) Hg') as [idg' Hlg'].
  (* The closures of the set of [x] are those of the set. *)
  assert (Hxcl : ∀ b : node, b ∈ map snd (U.set_function_slots F x) <-> b ∈ cl).
  { intros b. rewrite Hcl. split.
    - intros Hb. apply in_map_iff in Hb as ([g b0] & <- & Hb). cbn [snd].
      pose proof (set_function_slots_in F x g b0 Hb) as Hc'. rewrite Hx in Hc'.
      destruct (proj1 (Hsites g' idg' Hlg' g b0) Hc') as [Hg ->].
      exists g. auto.
    - intros (g & Hg & ->).
      assert (Hcg : g_constructor (graph_of_facts F) x (Field_function_slot g)
                      (sites g)).
      { rewrite Hx. apply (proj2 (Hsites g' idg' Hlg' g (sites g))). auto. }
      destruct (set_function_slots_has F x g _ Hcg) as (b' & Hb').
      pose proof (set_function_slots_in F x g b' Hb') as Hcb.
      rewrite Hx in Hcb.
      destruct (proj1 (Hsites g' idg' Hlg' g b') Hcb) as [_ Hbeq].
      apply in_map_iff. exists (g, b'). split; [ exact Hbeq | exact Hb' ]. }
  split.
  - intros Hne.
    assert (Hex : ∃ (f : field) (u : U.unboxed_field), (f, u) ∈ U.cr_fields r).
    { destruct (U.cr_fields r) as [ | [f u] fields]; [ contradiction | ].
      exists f, u. left. reflexivity. }
    destruct Hex as (f & u & Hin).
    assert (Hfin : f ∈ map fst (U.cr_fields r))
      by (apply in_map_iff; exists (f, u); auto).
    rewrite Hfields in Hin.
    destruct (URP.mk_unboxed_fields_in F T _ dominated to_unbox fuel x _ next'
                f u Hin)
      as (use & Huse).
    destruct (gfoc_ext is_local F T _ cl f use Hxcl Huse)
      as (use' & Huse').
    exists f. split; [ exact Hfin | ].
    rewrite (keyed_is_bound_among field_eqb).
    apply (keyed_among_in field field_eqb URP.field_eqb_decides).
    apply in_map_iff. exists (f, use'). auto.
  - intros f nested flow_to Hn Hft.
    rewrite Hfields in Hn.
    destruct (mk_unboxed_fields_nested F T _ dominated to_unbox fuel x _ next'
                f nested Hn)
      as (flow_to' & fuel' & s & next'' & Hft' & Hall & Hneq).
    destruct (gfoc_spec is_local F T [] cl f _ Hft)
      as (_ & _ & _ & Hys).
    destruct (gfoc_spec is_local F T [] _ f _ Hft')
      as (_ & _ & _ & Hys').
    assert (Hsame : ∀ y : node, y ∈ flow_to <-> y ∈ flow_to').
    { intros y. rewrite Hys, Hys'.
      split; intros (c & Hcin & Hy); exists c;
        (split; [ apply Hxcl; exact Hcin | exact Hy ]). }
    exists dominated, to_unbox, e.
    split; [ reflexivity | split; [ exact Hkinds | split; [ exact Huses | ] ] ].
    split.
    + rewrite forallb_forall in Hall |- *. intros y Hy. apply Hall.
      apply Hsame. exact Hy.
    + rewrite Hneq.
      destruct (nested_shape is_local F T [] dominated to_unbox e Huses
                  flow_to' fuel' s next'' Hall)
        as (fu & blk & nx & Heq).
      exists fu, blk, nx. rewrite Heq.
      rewrite (get_fields_ext F T
                 (get_direct_usages (plain_context is_local F T []) flow_to')
                 (get_direct_usages (plain_context is_local F T []) flow_to));
        [ reflexivity | ].
      apply mem_node_iff_eq. intros z. rewrite !get_direct_usages_iff.
      split; intros (y & Hy & H1 & H2); exists y;
        (split; [ apply Hsame; exact Hy | split; assumption ]).
Qed.

(* The closure types for every value, the representations keeping value
   slots. *)
Theorem schedule_stored_type_sound_slots :
  schedule_stored_type_sound_slots_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Hkinds
    Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hreprs Ht Hrv Hat
    Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (least_closed_tables is_local F T Hle) as Hc.
  exact (proj1 (rewrite_sound_u all_fixes eq_refl (or_introl eq_refl) eq_refl
                  eq_refl is_local F T sets tenv canon statics statics'
                  valuation valuation' true _ _ _
                  (rebuilt_changed_static_closed _ _ _) Hc Hle Hlocal
                  Hsets Henv Hfrag Halloc Hst
                  (statics_changed_none _ _ _ _ _) Hcopies
                  (fun _ => Hwhole) Hreprs
                  (unit_reprs_leaves_ok is_local F T dominated to_unbox tcr e
                     Hle Hkinds Hmut Hdomc Huses)
                  fuel)
           m t v v' Ht
           (rel_of_rc is_local F T statics statics' _ _
              (rebuilt_changed_static_closed _ _ _) Hc
              (statics_changed_none _ _ _ _ _) m n v v' Hrv Hat)
           Hsat).
Qed.

Theorem schedule_stored_type_sound_slots_landed :
  schedule_stored_type_sound_slots_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Hkinds
    Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hreprs Ht Hrv Hat
    Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (least_closed_tables is_local F T Hle) as Hc.
  exact (proj1 (rewrite_sound_u landed_fixes eq_refl (or_intror eq_refl) eq_refl
                  eq_refl is_local F T sets tenv canon statics statics'
                  valuation valuation' true _ _ _
                  (rebuilt_changed_static_closed _ _ _) Hc Hle Hlocal
                  Hsets Henv Hfrag Halloc Hst
                  (statics_changed_none _ _ _ _ _) Hcopies
                  (fun _ => Hwhole) Hreprs
                  (unit_reprs_leaves_ok is_local F T dominated to_unbox tcr e
                     Hle Hkinds Hmut Hdomc Huses)
                  fuel)
           m t v v' Ht
           (rel_of_rc is_local F T statics statics' _ _
              (rebuilt_changed_static_closed _ _ _) Hc
              (statics_changed_none _ _ _ _ _) m n v v' Hrv Hat)
           Hsat).
Qed.

(* The closure types for every value, the static sets whose
   representation changes included: the induction of [Changed_sound] for
   [rebuilt_static_changed], from a value at a node ([rel_of_rc]). *)
Lemma static_type_sound_gen (fx : fixes) (Hfb : fix_boxed fx = true)
    (Hff : fix_alias fx = true ∨ fix_deleted_field fx = true)
    (Hfr : fix_refine fx = true) (Hfn : fix_null fx = true)
    (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (cm : finite_map variable) (reprs : list (node * U.closure_repr))
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (n : node)
    (v v' : value) :
  schedule_solution is_local F T -> is_local_slots_only is_local ->
  sets_of_graph (graph_of_facts F) sets ->
  typing_env_satisfied_strictly statics valuation tenv ->
  env_in_fragment_with true valuation tenv ->
  statics_allocated (solution_of_tables T) statics ->
  statics_rebuilt_static_changed (graph_of_facts F) (solution_of_tables T)
    reprs statics statics' ->
  static_sets_whole_unchanged (solution_of_tables T) reprs statics statics' ->
  copies_valued tenv canon valuation valuation' ->
  reprs_of_sets (graph_of_facts F) reprs ->
  reprs_leaves_ok is_local F T cm reprs ->
  type_in_fragment_with true valuation t ->
  rebuilt_static_changed (graph_of_facts F) (solution_of_tables T) reprs v n
    v' ->
  metadata_at (solution_of_tables T) m n ->
  type_satisfied statics valuation v t ->
  type_satisfied statics' valuation' v'
    (rewrite_arbitrary_u fx
       (Rewrite_context F T is_local sets (map fst reprs)) tenv canon cm reprs
       fuel m t).
Proof.
  intros Hleast Hlocal Hsets Henv Hfrag Halloc Hst Hwhole Hcopies Hreprs
    Hleaves Ht Hrv Hat Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (least_closed_tables is_local F T Hle) as Hc.
  exact (proj1 (rewrite_sound_u fx Hfb Hff Hfr Hfn is_local F T sets tenv
                  canon statics statics' valuation valuation' true cm reprs _
                  (rebuilt_static_changed_unfold _ _ _) Hc Hle Hlocal Hsets
                  Henv Hfrag Halloc (statics_static_none _ _ _ _ _ Hst)
                  (statics_static_some _ _ _ _ _ Hst) Hcopies
                  (fun _ => Hwhole) Hreprs Hleaves fuel)
           m t v v' Ht
           (rel_of_rc is_local F T statics statics' _ _
              (rebuilt_static_changed_unfold _ _ _) Hc
              (statics_static_some _ _ _ _ _ Hst) m n v v' Hrv Hat)
           Hsat).
Qed.

Theorem schedule_static_type_sound : schedule_static_type_sound_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Henv
    Hfrag Halloc Hst Hwhole Hcopies Hreprs Hnoslots Ht Hrv Hat Hsat.
  apply (static_type_sound_gen all_fixes eq_refl (or_introl eq_refl) eq_refl
           eq_refl is_local F T sets tenv canon statics statics' valuation
           valuation' _ _ fuel m t n v v');
    try assumption.
  exact (reprs_leaves_ok_of_no_slots is_local F T _ _ Hnoslots).
Qed.

Theorem schedule_static_type_sound_landed :
  schedule_static_type_sound_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Henv
    Hfrag Halloc Hst Hwhole Hcopies Hreprs Hnoslots Ht Hrv Hat Hsat.
  apply (static_type_sound_gen landed_fixes eq_refl (or_intror eq_refl)
           eq_refl eq_refl is_local F T sets tenv canon statics statics'
           valuation valuation' _ _ fuel m t n v v');
    try assumption.
  exact (reprs_leaves_ok_of_no_slots is_local F T _ _ Hnoslots).
Qed.

Theorem schedule_static_type_sound_slots :
  schedule_static_type_sound_slots_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Hkinds
    Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hreprs Ht Hrv Hat
    Hsat.
  apply (static_type_sound_gen all_fixes eq_refl (or_introl eq_refl) eq_refl
           eq_refl is_local F T sets tenv canon statics statics' valuation
           valuation' _ _ fuel m t n v v');
    try assumption.
  apply (unit_reprs_leaves_ok is_local F T dominated to_unbox tcr e);
    try assumption.
  exact (types_facts_of_schedule _ _ _ Hleast).
Qed.

Theorem schedule_static_type_sound_slots_landed :
  schedule_static_type_sound_slots_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Hkinds
    Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hreprs Ht Hrv Hat
    Hsat.
  apply (static_type_sound_gen landed_fixes eq_refl (or_intror eq_refl)
           eq_refl eq_refl is_local F T sets tenv canon statics statics'
           valuation valuation' _ _ fuel m t n v v');
    try assumption.
  apply (unit_reprs_leaves_ok is_local F T dominated to_unbox tcr e);
    try assumption.
  exact (types_facts_of_schedule _ _ _ Hleast).
Qed.

(* The statements with [changed_unstored], as corollaries. *)
Theorem schedule_changed_type_sound_slots :
  schedule_changed_type_sound_slots_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v_mid v' Hleast Hlocal Hsets
    Hkinds Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hunst Hreprs
    Ht Hcis Hrv Hat Hch Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (least_closed_tables is_local F T Hle) as Hc.
  exact (schedule_stored_type_sound_slots is_local F T sets dominated to_unbox
           tcr e tenv canon statics statics' valuation valuation' fuel m t n v
           v' Hleast Hlocal Hsets Hkinds Hmut Henv Hfrag Halloc
           (statics_changed_of_unstored F T _ Hunst _ _ Hst)
           (sets_whole_of_unstored T _ _ _ Hwhole) Hcopies Hdomc Huses Hreprs
           Ht
           (rebuilt_changed_of_runs is_local F T _ Hc Hunst statics n v v_mid
              v' Hcis Hrv Hch)
           Hat Hsat).
Qed.

Theorem schedule_changed_type_sound_slots_landed :
  schedule_changed_type_sound_slots_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v_mid v' Hleast Hlocal Hsets
    Hkinds Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hunst Hreprs
    Ht Hcis Hrv Hat Hch Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (least_closed_tables is_local F T Hle) as Hc.
  exact (schedule_stored_type_sound_slots_landed is_local F T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation' fuel
           m t n v v' Hleast Hlocal Hsets Hkinds Hmut Henv Hfrag Halloc
           (statics_changed_of_unstored F T _ Hunst _ _ Hst)
           (sets_whole_of_unstored T _ _ _ Hwhole) Hcopies Hdomc Huses Hreprs
           Ht
           (rebuilt_changed_of_runs is_local F T _ Hc Hunst statics n v v_mid
              v' Hcis Hrv Hch)
           Hat Hsat).
Qed.

(* ======================================================================== *)
(* The fixes to land                                                        *)
(* ======================================================================== *)
